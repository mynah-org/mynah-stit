#!/usr/bin/env python3
"""Direct MCD / F0 and speaker-similarity runner for STIT: VERSA's recipes without VERSA's scorer, exact DTW, and a
feature cache keyed by audio content. Writes ``stit.observation/0``.

RESEARCH PROTOTYPE, optional, next to ``versa_runner.py`` (which stays the comparison backend). It runs in VERSA's
environment (numpy, scipy, pyworld, pysptk, librosa; for speaker also torch, ESPnet and VERSA's model loader).

    python direct_runner.py --items items.jsonl [more.jsonl ...] --out observations.jsonl \\
        --config versa_whitelist.json --provenance provenance.json --work-dir WORK [--weights-dir DIR] \\
        [--features FEATURE_DIR] [--metrics mcd_f0,speaker] [--workers N --threads-per-worker T]

What is the same as VERSA (``versa.sequence_metrics.mcd_f0``, ``versa.utterance_metrics.speaker``, VERSA 1.1.0):
the audio loading (soundfile, first channel, float64), the pair sample-rate alignment (the higher rate is resampled
to the lower with scipy's resample_poly), the WORLD analysis (int16 scaling, 255-tap 70 Hz low-cut FIR, Harvest F0,
CheapTrick envelope), SPTK mel-cepstrum (sp2mc), the normalised power and its -20 dB frame selection, the MCD and
F0 formulas, the RawNet3 model loading and the 16 kHz resampling before the speaker embedding. The metric
parameters are read from the same whitelist entries.

What differs, on purpose:
- the alignment is an exact DTW (scipy cdist euclidean + librosa.sequence.dtw) instead of fastdtw radius 1;
- the aperiodicity (D4C), which VERSA computes and never uses for these measures, is not computed;
- the normalised power is computed with one vectorised sum instead of a per-frame Python loop (same formula), and
  the mel-cepstrum with SPTK's warping applied as one matrix product over all frames (same result as pysptk.sp2mc
  to rounding; tested where pysptk is installed);
- features and embeddings are computed once per distinct (audio sha256, analysis sample rate, feature identity) and
  stored in a feature directory, so a reference (real recording, prompt) shared by several checkpoints' items is
  analysed once; the identity covers the parameters, the code version and the library versions.

The evaluator names (``stit-direct:mcd_f0``, ``stit-direct:speaker``) differ from VERSA's, so the two backends'
numbers are never mixed. Input checks, resource limits and the observation contract are those of versa_runner.
The module imports the standard library only at top level.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import versa_runner as vr  # noqa: E402  (sibling script, not a package)

DIRECT_VERSION = "0.1"
FEATURE_SCHEMA = "stit.feature_cache/1"
FEATURE_CODE = {"world_mcep": "2", "spk_embedding": "1"}   # bump when the extraction code changes
METRICS = {"mcd_f0": "ref_audio", "speaker": "prompt_audio"}
MEASURES = {"mcd_f0": ["mcd", "f0_corr", "f0_rmse"], "speaker": ["spk_similarity"]}
WORLD_KEYS = ("f0min", "f0max", "mcep_shift", "mcep_fftl", "mcep_dim", "mcep_alpha", "filter_cutoff")
MCD_DEFAULTS = {"f0min": 40, "f0max": 800, "mcep_shift": 5, "mcep_fftl": 1024, "mcep_dim": 39, "mcep_alpha": 0.466,
                "filter_cutoff": 70, "power_threshold": -20}
LICENCE = {"mcd_f0": {"code": "pyworld MIT (bundles WORLD, modified BSD); pysptk MIT (bundles SPTK, modified BSD); "
                              "librosa ISC; scipy BSD-3-Clause; numpy BSD-3-Clause",
                      "weights": "none (signal processing)"}}


# --------------------------------------------------------------------------------------------- features (pure)
def spc2npow(sp):
    """Normalised power (dB) of a WORLD power envelope (T, fftl/2 + 1): VERSA's per-frame formula
    (sp[0] + sp[fftl/2] + 2 * sum(sp[1:fftl/2])) / fftl, vectorised over frames."""
    import numpy as np
    sp = np.asarray(sp, dtype=np.float64)
    half = sp.shape[1] - 1
    power = (sp[:, 0] + sp[:, half] + 2.0 * sp[:, 1:half].sum(axis=1)) / (2 * half)
    return 10.0 * np.log10(power / np.mean(power))


_FREQT = {}


def freqt_matrix(n: int, order: int, alpha: float):
    """SPTK's frequency warping (pysptk.freqt) as an (n, order + 1) matrix: freqt is linear in the cepstrum, so its
    rows are the warped unit vectors. Built once per (n, order, alpha)."""
    import numpy as np
    import pysptk
    if (n, order, alpha) not in _FREQT:
        eye = np.eye(n)
        _FREQT[(n, order, alpha)] = np.stack([pysptk.freqt(eye[k], order, alpha) for k in range(n)])
    return _FREQT[(n, order, alpha)]


def sp2mc(sp, order: int, alpha: float):
    """pysptk.sp2mc for a (T, fftl/2 + 1) power envelope, all frames at once: log, inverse real FFT, c0 halved per
    frame, then one matrix product for the warping (pysptk applies the same steps frame by frame)."""
    import numpy as np
    c = np.fft.irfft(np.log(np.asarray(sp, dtype=np.float64)))
    c[:, 0] /= 2.0
    return c @ freqt_matrix(c.shape[1], order, alpha)


def low_cut(x, fs: int, cutoff: float = 70):
    import numpy as np
    from scipy.signal import firwin, lfilter
    return lfilter(firwin(255, cutoff / (fs // 2), pass_zero=False), 1, np.asarray(x, dtype=np.float64))


def world_features(x, fs: int, p: dict) -> dict:
    """{mcep, npow, f0} of one signal (float scale): VERSA's world_extract without the aperiodicity."""
    import numpy as np
    import pyworld as pw
    x = low_cut(np.asarray(x, dtype=np.float64) * np.iinfo(np.int16).max, fs, p["filter_cutoff"])
    f0, t = pw.harvest(x, fs, f0_floor=p["f0min"], f0_ceil=p["f0max"], frame_period=p["mcep_shift"])
    sp = pw.cheaptrick(x, f0, t, fs, fft_size=p["mcep_fftl"])
    return {"mcep": sp2mc(sp, p["mcep_dim"], p["mcep_alpha"]), "npow": spc2npow(sp), "f0": f0}


def exact_dtw(a, b) -> tuple:
    """(i, j) index arrays of the optimal DTW path between two frame sequences, euclidean frame distance, steps
    (1,1), (0,1), (1,0) with equal weights (librosa.sequence.dtw), from the first frame pair to the last."""
    import librosa
    from scipy.spatial.distance import cdist
    _, wp = librosa.sequence.dtw(C=cdist(a, b), backtrack=True)
    wp = wp[::-1]
    return wp[:, 0], wp[:, 1]


def mcd_f0_values(P: dict, G: dict, power_threshold: float, max_cells: float, align=exact_dtw) -> dict:
    """{measure: (value, reason)} from the features of the generated (P) and the reference (G) signal (pure given
    ``align``). Same formulas as VERSA's DTW branch; a value VERSA would return as NaN has its reason."""
    import numpy as np
    from scipy.stats import pearsonr
    out = {}
    a, b = P["mcep"][P["npow"] > power_threshold], G["mcep"][G["npow"] > power_threshold]
    if not len(a) or not len(b):
        out["mcd"] = (None, f"no frame above the {power_threshold} dB power threshold")
    elif len(a) * len(b) > max_cells:
        out["mcd"] = (None, f"{len(a)} x {len(b)} frames exceed the exact-DTW limit of {max_cells:.0f} cells")
    else:
        i, j = align(a, b)
        out["mcd"] = (float(np.mean(10.0 / np.log(10.0) * np.sqrt(2 * np.sum((a[i] - b[j]) ** 2, 1)))), "")
    ip, ig = np.where(P["f0"] > 0)[0], np.where(G["f0"] > 0)[0]
    if not len(ip) or not len(ig):
        why = "no voiced frame (F0 > 0) in " + ("the generated audio" if not len(ip) else "the reference")
        out["f0_rmse"] = out["f0_corr"] = (None, why)
    elif len(ip) * len(ig) > max_cells:
        why = f"{len(ip)} x {len(ig)} voiced frames exceed the exact-DTW limit of {max_cells:.0f} cells"
        out["f0_rmse"] = out["f0_corr"] = (None, why)
    else:
        i, j = align(P["mcep"][ip], G["mcep"][ig])
        x, y = P["f0"][ip][i], G["f0"][ig][j]
        out["f0_rmse"] = (float(np.sqrt(np.mean((x - y) ** 2))), "")
        if np.all(x == x[0]) or np.all(y == y[0]):
            out["f0_corr"] = (None, "constant F0 on the aligned path: correlation undefined")
        else:
            out["f0_corr"] = (float(pearsonr(x, y)[0]), "")
    return out


def cosine(u, v) -> float:
    import numpy as np
    return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))


def resample(x, sr_from: int, sr_to: int):
    """VERSA's resample_audio: polyphase, ratio reduced by the gcd."""
    if sr_from == sr_to:
        return x
    from scipy.signal import resample_poly
    g = math.gcd(int(sr_from), int(sr_to))
    return resample_poly(x, int(sr_to) // g, int(sr_from) // g)


def load_mono(path: str) -> tuple:
    """(first channel as float64, sample rate), as VERSA's soundfile io + wav_normalize."""
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x[:, 0]
    return np.ascontiguousarray(x, dtype=np.float64), int(sr)


# --------------------------------------------------------------------------------------------- feature store
def feature_key(kind: str, audio_sha: str, source_sr: int, analysis_sr: int, identity: dict) -> str:
    """The content key of one feature set (pure): what was analysed (bytes sha256, its rate, the rate it was
    analysed at) and how (the feature identity: parameters, code version, library versions)."""
    return vr.sha256_json({"schema": FEATURE_SCHEMA, "kind": kind, "audio_sha256": audio_sha, "source_sr": source_sr,
                           "analysis_sr": analysis_sr, "identity": identity})


class FeatureStore:
    """A directory of ``<key>.npz`` files; writes are atomic (temporary file + rename), so worker processes can
    share it. A file that cannot be read counts as a miss and is recomputed."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def get(self, key: str):
        import numpy as np
        p = self.path(key)
        if not p.exists():
            return None
        try:
            with np.load(p) as z:
                return {k: z[k] for k in z.files}
        except Exception:                                   # noqa: BLE001 (a damaged entry is just recomputed)
            return None

    def put(self, key: str, arrays: dict) -> None:
        import numpy as np
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, p)


# --------------------------------------------------------------------------------------------- worker side
_W = {}


def _init_worker(threads, speaker_cfg):
    if threads is not None:
        os.environ.update({k: str(threads) for k in vr.THREAD_VARS})
    _W["speaker_cfg"] = speaker_cfg
    _W["threads"] = threads


def _speaker_model():
    if "speaker" not in _W:
        import torch
        from versa.utterance_metrics.speaker import speaker_model_setup
        if _W.get("threads"):
            torch.set_num_threads(int(_W["threads"]))
        cfg = _W["speaker_cfg"]
        _W["speaker"] = speaker_model_setup(model_tag=cfg["model_tag"], cache_dir=cfg.get("cache_dir"), use_gpu=False)
    return _W["speaker"]


def compute_feature(job: dict) -> dict:
    """Compute (or find) one feature set; job: {kind, key, path, source_sr, analysis_sr, store, params}."""
    store = FeatureStore(job["store"])
    t0 = time.perf_counter()
    if store.get(job["key"]) is not None:
        return {"key": job["key"], "computed": False, "seconds": round(time.perf_counter() - t0, 4)}
    try:
        x, sr = load_mono(job["path"])
        x = resample(x, sr, job["analysis_sr"])
        if job["kind"] == "world_mcep":
            arrays = world_features(x, job["analysis_sr"], job["params"])
        else:
            import numpy as np
            y = resample(x, job["analysis_sr"], 16000)
            arrays = {"embedding": np.asarray(_speaker_model()(y).squeeze(0).cpu().numpy(), dtype=np.float64)}
        store.put(job["key"], arrays)
    except Exception as e:                                  # noqa: BLE001 (reported per file, never fatal)
        return {"key": job["key"], "computed": False, "error": f"{type(e).__name__}: {str(e)[:200]}",
                "seconds": round(time.perf_counter() - t0, 4)}
    return {"key": job["key"], "computed": True, "seconds": round(time.perf_counter() - t0, 4)}


def compute_pair(job: dict) -> dict:
    """The measures of one item from its two stored feature sets; job: {idx, metric, keys, store, ...}."""
    store = FeatureStore(job["store"])
    t0 = time.perf_counter()
    P, G = store.get(job["keys"][0]), store.get(job["keys"][1])
    if P is None or G is None:
        return {"idx": job["idx"], "error": "feature extraction failed: " + job.get("feature_error", "missing")}
    try:
        if job["metric"] == "mcd_f0":
            vals = mcd_f0_values(P, G, job["power_threshold"], job["max_cells"])
        else:
            vals = {"spk_similarity": (cosine(P["embedding"], G["embedding"]), "")}
    except Exception as e:                                  # noqa: BLE001
        return {"idx": job["idx"], "error": f"{type(e).__name__}: {str(e)[:200]}"}
    return {"idx": job["idx"], "values": vals, "seconds": round(time.perf_counter() - t0, 4)}


def _map(fn, jobs: list, workers: int, threads, speaker_cfg) -> list:
    if workers <= 1 or len(jobs) <= 1:
        _init_worker(threads if workers > 1 else None, speaker_cfg)
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                             initargs=(threads, speaker_cfg)) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


# --------------------------------------------------------------------------------------------- planning (pure)
def mcd_params(entry: dict) -> dict:
    cfg = entry["versa"]
    if not cfg.get("dtw", False):
        raise vr.UsageError("the direct mcd_f0 runner implements the DTW variant only (config dtw: true)")
    return {k: cfg.get(k, v) for k, v in MCD_DEFAULTS.items()}


def evaluator(metric: str, entry: dict, prov: dict, libs: dict, extra: dict) -> dict:
    """The evaluator identity of a direct metric (pure)."""
    if metric == "mcd_f0":
        cfg = dict(mcd_params(entry), dtw="exact", **extra)
        ev = {"name": "stit-direct:mcd_f0", "version": DIRECT_VERSION, "weights_sha256": None,
              "config_sha256": vr.sha256_json(cfg),
              "upstream": {"tool": "stit-direct", "recipe": "versa mcd_f0 (WORLD harvest + cheaptrick, SPTK sp2mc), "
                           "no aperiodicity", "dtw": "exact: scipy cdist euclidean + librosa.sequence.dtw",
                           "libs": libs, "feature_code": FEATURE_CODE["world_mcep"]},
              "licence": dict(LICENCE["mcd_f0"])}
    else:
        base = vr.evaluator(entry, prov)
        ev = {"name": "stit-direct:speaker", "version": DIRECT_VERSION, "weights_sha256": base["weights_sha256"],
              "config_sha256": vr.sha256_json({"model_tag": entry["versa"].get("model_tag")}),
              "upstream": {"tool": "stit-direct", "model": entry.get("model"), "loader": "versa speaker_model_setup",
                           "model_revision": base["upstream"]["model_revision"], "libs": libs,
                           "feature_code": FEATURE_CODE["spk_embedding"]},
              "licence": dict(entry["licence"])}
    return ev


def feature_identity(metric: str, entry: dict, prov: dict, libs: dict) -> dict:
    """What a stored feature set depends on besides the audio (pure)."""
    if metric == "mcd_f0":
        p = mcd_params(entry)
        return {"kind": "world_mcep", "params": {k: p[k] for k in WORLD_KEYS}, "code": FEATURE_CODE["world_mcep"],
                "libs": {k: libs.get(k) for k in ("numpy", "scipy", "pyworld", "pysptk")}}
    return {"kind": "spk_embedding", "model_tag": entry["versa"].get("model_tag"),
            "weights_sha256": vr.evaluator(entry, prov)["weights_sha256"], "code": FEATURE_CODE["spk_embedding"],
            "libs": {k: libs.get(k) for k in ("torch", "espnet", "scipy")}}


def pair_jobs(items: list, p: dict, metric: str, ident: dict, sha, rate, store: str) -> tuple:
    """(feature jobs, deduplicated by key; pair jobs) of one pass (pure given ``sha``: path -> sha256, ``rate``:
    path -> sample rate). The pair is analysed at the lower of its two rates, as VERSA does."""
    feats, pairs = {}, []
    for idx in p["keys"].values():
        it = items[idx]
        paths = (it["audio"], it[METRICS[metric]])
        fs = min(rate(paths[0]), rate(paths[1]))
        keys = []
        for path in paths:
            k = feature_key(ident["kind"], sha(path), rate(path), fs, ident)
            keys.append(k)
            feats.setdefault(k, {"kind": ident["kind"], "key": k, "path": path, "source_sr": rate(path),
                                 "analysis_sr": fs, "store": store, "params": ident.get("params")})
        pairs.append({"idx": idx, "metric": metric, "keys": keys, "store": store})
    return list(feats.values()), pairs


def to_observations(items: list, p: dict, metric: str, ev: dict, results: dict) -> list:
    """Observations of one pass (pure): plan abstentions / errors, then each item's values (MEASURED), reasons
    (ABSTAINED) or failure (ERROR). Every (item, measure) gets exactly one observation."""
    out, per = [], {}
    for idx, why in p["abstain"].items():
        per[idx] = [vr._obs(items[idx], ev, m, None, vr.ABSTAINED, why) for m in MEASURES[metric]]
    for idx, why in p["error"].items():
        per[idx] = [vr._obs(items[idx], ev, m, None, vr.ERROR, why) for m in MEASURES[metric]]
    for _key, idx in p["keys"].items():
        r = results.get(idx) or {"error": "not scored"}
        obs = []
        for m in MEASURES[metric]:
            unit = {"mcd": "dB", "f0_rmse": "Hz"}.get(m)
            if "error" in r:
                obs.append(vr._obs(items[idx], ev, m, None, vr.ERROR, r["error"], unit))
                continue
            v, why = r["values"].get(m, (None, "no value"))
            if v is None or not math.isfinite(v):
                obs.append(vr._obs(items[idx], ev, m, None, vr.ABSTAINED, why or f"non-finite value ({v})", unit))
            else:
                obs.append(vr._obs(items[idx], ev, m, round(v, 6), vr.MEASURED, "", unit))
        per[idx] = obs
    for idx in sorted(per):
        out += per[idx]
    return out


def library_versions() -> dict:
    """Versions of the libraries the features depend on (imports them)."""
    import importlib.metadata as md
    out = {}
    for name in ("numpy", "scipy", "pyworld", "pysptk", "librosa", "torch", "espnet"):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


# --------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, help="stit.versa_whitelist/1 JSON (the mcd_f0 / speaker entries)")
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--work-dir", required=True, help="new directory for the summary")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--metrics", default="mcd_f0,speaker", help="comma-separated: mcd_f0, speaker")
    ap.add_argument("--features", default=None, help="feature directory reused across runs (default: inside "
                    "--work-dir, so only reuse within the run)")
    ap.add_argument("--max-dtw-cells", type=float, default=5e7, help="largest frames x frames exact DTW "
                    "(memory: about 24 bytes per cell)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--threads-per-worker", type=int, default=None)
    ap.add_argument("--min-available-gb", type=float, default=2.0)
    ap.add_argument("--ram-per-worker-gb", type=float, default=0.0)
    a = ap.parse_args(argv)
    try:
        lines = []
        for path in a.items:
            lines += Path(path).read_text(encoding="utf-8").splitlines()
        items = vr.load_items(lines)
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        entries = {e["versa"]["name"]: e for e in vr.check_config(cfg)}
        metrics = a.metrics.split(",")
        bad = [m for m in metrics if m not in METRICS or m not in entries]
        if bad:
            raise vr.UsageError(f"--metrics {bad}: must be among {sorted(METRICS)} and present in the config")
        limits = dict(vr.INPUT_LIMITS, **(cfg.get("input_checks") or {}))
        if set(limits) - set(vr.INPUT_LIMITS):
            raise vr.UsageError(f"input_checks has unknown keys: {sorted(set(limits) - set(vr.INPUT_LIMITS))}")
        for m in metrics:
            if m == "mcd_f0":
                mcd_params(entries[m])
        res = vr.resource_plan(a.workers, a.threads_per_worker, a.max_workers, os.cpu_count() or 1)
        prov = json.loads(Path(a.provenance).read_text(encoding="utf-8"))
        work, out = Path(a.work_dir), Path(a.out)
        if work.exists() or out.exists():
            raise vr.UsageError("--work-dir and --out must be new paths (nothing is overwritten)")
    except (vr.UsageError, OSError, json.JSONDecodeError, KeyError) as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 3
    avail = vr.mem_available_bytes(vr.read_meminfo())
    refusal = vr.memory_refusal(avail, a.min_available_gb, a.ram_per_worker_gb, res["workers"])
    if refusal:
        print(f"resource guard: {refusal}; nothing was run", file=sys.stderr)
        return 4
    work.mkdir(parents=True)
    store = str(Path(a.features) if a.features else work / "features")
    libs = library_versions()
    checked, shas = {}, {}

    def check(path):
        if path not in checked:
            checked[path] = vr.check_file(path, limits)
        return checked[path]

    def sha(path):
        if path not in shas:
            shas[path] = vr.file_sha256(path)
        return shas[path]

    def rate(path):
        return check(path)[2]["sr"]

    t0 = time.time()
    # one pass per metric: their second inputs (ref_audio, prompt_audio) differ
    passes = {p["entries"][0]["versa"]["name"]: p for p in vr.plan(items, [entries[m] for m in metrics], check=check)}
    check_s = round(time.time() - t0, 2)
    obs, summary_passes = [], {}
    for metric in metrics:
        p, entry = passes[metric], entries[metric]
        ident = feature_identity(metric, entry, prov, libs)
        t1 = time.time()
        feats, pairs = pair_jobs(items, p, metric, ident, sha, rate, store)
        t_plan = time.time() - t1
        spk_cfg = None
        if metric == "speaker":
            spk_cfg = {"model_tag": entry["versa"].get("model_tag"),
                       "cache_dir": vr.expand(entry["versa"].get("cache_dir"), a.weights_dir)}
        t1 = time.time()
        fres = _map(compute_feature, feats, res["workers"], res["threads"], spk_cfg)
        t_feat = time.time() - t1
        ferr = {r["key"]: r["error"] for r in fres if r.get("error")}
        thr = mcd_params(entry)["power_threshold"] if metric == "mcd_f0" else None
        for j in pairs:
            j.update(power_threshold=thr, max_cells=a.max_dtw_cells)
            errs = [ferr[k] for k in j["keys"] if k in ferr]
            if errs:
                j["feature_error"] = errs[0]
        t1 = time.time()
        pw = res["workers"] if metric == "mcd_f0" else 1   # a cosine is cheaper than a process start
        presults = {r["idx"]: r for r in _map(compute_pair, pairs, pw, res["threads"], None)}
        t_pair = time.time() - t1
        ev = evaluator(metric, entry, prov, libs, {"max_dtw_cells": a.max_dtw_cells} if metric == "mcd_f0" else {})
        obs += to_observations(items, p, metric, ev, presults)
        computed = [r["seconds"] for r in fres if r["computed"]]
        summary_passes[metric] = {
            "items": len(p["keys"]), "features": len(feats), "computed": len(computed),
            "reused": sum(1 for r in fres if not r["computed"] and not r.get("error")), "feature_errors": len(ferr),
            "seconds": {"plan_and_sha": round(t_plan, 2), "features_wall": round(t_feat, 2),
                        "features_cpu_sum": round(sum(computed), 2), "pairs_wall": round(t_pair, 2),
                        "pairs_cpu_sum": round(sum(r.get("seconds", 0) for r in presults.values()), 2)}}
    out.write_text("".join(json.dumps(o, sort_keys=True, ensure_ascii=False) + "\n" for o in obs), encoding="utf-8")
    summary = {"items": len(items), "observations": len(obs), "passes": summary_passes, "libs": libs,
               "coverage": vr.coverage(obs), "features": store,
               "resources": dict(res, mem_available_gb_at_start=round(avail / 2 ** 30, 2) if avail else None),
               "input_checks": {"limits": limits, "seconds": check_s,
                                "invalid": {path: {"status": st, "reason": why, "facts": facts}
                                            for path, (st, why, facts) in sorted(checked.items()) if st}}}
    (work / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"observations": len(obs), "passes": summary_passes}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
