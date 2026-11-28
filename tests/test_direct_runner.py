"""Direct MCD / F0 and speaker runner (examples/runners/direct_runner.py): formulas, exact DTW, feature store,
planning and the observation contract. pyworld / pysptk / torch are never needed: the WORLD analysis is replaced by
a numpy stand-in where main() runs."""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from stit import calibration, observation

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "examples" / "runners" / "direct_runner.py"
spec = importlib.util.spec_from_file_location("direct_runner", RUNNER)
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)

PROV = {"versa": {"version": "1.1.0", "git_sha": "ba953364fa1f642885136e029e4dbea1e1a8303f"},
        "weights": {"speaker": {"revision": "r1", "files": {"a.pth": {"sha256": "aa", "bytes": 1}}}}}
LIC = {"code": "Apache-2.0", "weights": "CC-BY-4.0"}
MCD = {"versa": {"name": "mcd_f0", "f0min": 40, "f0max": 800, "mcep_shift": 5, "mcep_fftl": 1024, "mcep_dim": 39,
                 "mcep_alpha": 0.466, "seq_mismatch_tolerance": 0.1, "power_threshold": -20, "dtw": True},
       "licence": LIC, "model": None}
SPK = {"versa": {"name": "speaker", "model_tag": "espnet/voxcelebs12_rawnet3@x", "cache_dir": "${WEIGHTS}/z"},
       "licence": LIC, "model": "rawnet3"}


def test_module_imports_the_standard_library_and_its_sibling_only():
    tree = ast.parse(RUNNER.read_text())
    top = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
           for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
           for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert top <= {"__future__", "argparse", "json", "math", "os", "sys", "time", "pathlib", "versa_runner"}, top


def test_vectorised_normalised_power_equals_versas_per_frame_loop():
    sp = np.random.default_rng(0).random((50, 513)) + 1e-3

    def loop(v):                                               # VERSA's _spvec2pow
        half = len(v) - 1
        p = v[0] + v[half]
        for k in range(1, half):
            p += 2.0 * v[k]
        return p / (2 * half)
    npow = np.apply_along_axis(loop, 1, sp)
    ref = 10.0 * np.log10(npow / np.mean(npow))
    assert np.allclose(dr.spc2npow(sp), ref, rtol=0, atol=1e-11)


def test_matrix_mel_cepstrum_equals_pysptk_frame_by_frame():
    pysptk = pytest.importorskip("pysptk")
    sp = np.random.default_rng(2).random((30, 513)) + 1e-3
    assert np.allclose(dr.sp2mc(sp, 39, 0.466), pysptk.sp2mc(sp, 39, 0.466), rtol=0, atol=1e-10)


def brute_dtw_cost(a, b):
    C = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    D = np.full((len(a) + 1, len(b) + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D[-1, -1]


def test_exact_dtw_is_a_valid_optimal_path():
    pytest.importorskip("librosa")                # exact DTW: the runner's optional extras
    pytest.importorskip("scipy")
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((23, 4)), rng.standard_normal((31, 4))
    i, j = dr.exact_dtw(a, b)
    assert (i[0], j[0]) == (0, 0) and (i[-1], j[-1]) == (22, 30)
    steps = set(zip(np.diff(i).tolist(), np.diff(j).tolist()))
    assert steps <= {(1, 1), (0, 1), (1, 0)}
    assert np.isclose(np.linalg.norm(a[i] - b[j], axis=1).sum(), brute_dtw_cost(a, b))


def feats(n=40, seed=0, voiced=True):
    rng = np.random.default_rng(seed)
    f0 = 100 + 20 * np.sin(np.arange(n) / 5) if voiced else np.zeros(n)
    return {"mcep": rng.standard_normal((n, 40)), "npow": np.zeros(n), "f0": np.asarray(f0, dtype=np.float64)}


def test_mcd_f0_formulas_and_reasons():
    pytest.importorskip("librosa")                # exact DTW: the runner's optional extras
    pytest.importorskip("scipy")
    P = feats()
    v = dr.mcd_f0_values(P, P, -20, 1e7)
    assert v["mcd"] == (0.0, "") and v["f0_rmse"] == (0.0, "") and np.isclose(v["f0_corr"][0], 1.0)
    G = feats(seed=1)
    a, b = P["mcep"], G["mcep"]
    i, j = dr.exact_dtw(a, b)
    expect = np.mean(10 / np.log(10) * np.sqrt(2 * np.sum((a[i] - b[j]) ** 2, 1)))
    assert np.isclose(dr.mcd_f0_values(P, G, -20, 1e7)["mcd"][0], expect)
    quiet = dict(P, npow=np.full(40, -30.0))
    assert "power threshold" in dr.mcd_f0_values(quiet, G, -20, 1e7)["mcd"][1]
    assert "no voiced frame" in dr.mcd_f0_values(feats(voiced=False), G, -20, 1e7)["f0_corr"][1]
    assert "exact-DTW limit" in dr.mcd_f0_values(P, G, -20, 100)["mcd"][1]
    flat = dict(P, f0=np.full(40, 120.0))
    v = dr.mcd_f0_values(flat, G, -20, 1e7)
    assert v["f0_corr"][0] is None and "constant" in v["f0_corr"][1] and v["f0_rmse"][0] > 0


def test_feature_keys_follow_content_rate_and_identity(tmp_path):
    ident = dr.feature_identity("mcd_f0", MCD, PROV, {"numpy": "2", "scipy": "1", "pyworld": "0.3", "pysptk": "1"})
    k = dr.feature_key("world_mcep", "aa", 16000, 16000, ident)
    assert k == dr.feature_key("world_mcep", "aa", 16000, 16000, json.loads(json.dumps(ident)))
    assert len({k, dr.feature_key("world_mcep", "ab", 16000, 16000, ident),
                dr.feature_key("world_mcep", "aa", 24000, 16000, ident),
                dr.feature_key("world_mcep", "aa", 16000, 16000, dict(ident, code="99")),
                dr.feature_key("world_mcep", "aa", 16000, 16000, dict(ident, libs={"pyworld": "0.4"}))}) == 5
    alpha = json.loads(json.dumps(MCD))
    alpha["versa"]["mcep_alpha"] = 0.42
    assert dr.feature_identity("mcd_f0", alpha, PROV, {}) != dr.feature_identity("mcd_f0", MCD, PROV, {})
    thr = json.loads(json.dumps(MCD))
    thr["versa"]["power_threshold"] = -30                        # a pair parameter: the features are the same
    assert dr.feature_identity("mcd_f0", thr, PROV, {}) == dr.feature_identity("mcd_f0", MCD, PROV, {})
    st = dr.FeatureStore(tmp_path / "f")
    assert st.get(k) is None
    st.put(k, {"mcep": np.ones((2, 3)), "f0": np.zeros(2)})
    got = st.get(k)
    assert got["mcep"].shape == (2, 3) and not list((tmp_path / "f").rglob("*.tmp.npz"))
    st.path(k).write_bytes(b"broken")
    assert st.get(k) is None


def test_mcd_needs_the_dtw_variant():
    nodtw = json.loads(json.dumps(MCD))
    nodtw["versa"]["dtw"] = False
    with pytest.raises(Exception, match="DTW variant"):
        dr.mcd_params(nodtw)


def test_a_shared_reference_is_one_feature_job_at_the_pair_rate():
    its = [{"item": f"x/{i}", "system": f"ckpt{i}", "lang": "en", "audio": f"/g/{i}.wav", "ref_audio": "/r/0.wav"}
           for i in range(3)]
    p = {"role": "ref_audio", "keys": {f"k{i:06d}": i for i in range(3)}, "abstain": {}, "error": {}}
    rates = {"/g/0.wav": 16000, "/g/1.wav": 16000, "/g/2.wav": 24000, "/r/0.wav": 24000}
    ident = dr.feature_identity("mcd_f0", MCD, PROV, {})
    fj, pj = dr.pair_jobs(its, p, "mcd_f0", ident, lambda path: "sha:" + path, rates.get, "/store")
    assert len(pj) == 3 and len(fj) == 5                       # 3 generated + the reference at 16 kHz and 24 kHz
    assert pj[0]["keys"][1] == pj[1]["keys"][1] != pj[2]["keys"][1]
    assert {j["analysis_sr"] for j in fj if j["path"] == "/r/0.wav"} == {16000, 24000}


def test_every_item_and_measure_gets_one_observation():
    its = [{"item": f"x/{i}", "system": "s", "lang": "en", "audio": f"/g/{i}.wav", "ref_audio": "/r.wav"}
           for i in range(4)]
    p = {"role": "ref_audio", "keys": {"k000000": 0, "k000001": 1}, "abstain": {2: "input missing: ref_audio"},
         "error": {3: "audio file not found"}}
    res = {0: {"idx": 0, "values": {"mcd": (5.0, ""), "f0_corr": (None, "constant F0"), "f0_rmse": (float("nan"), "")}},
           1: {"idx": 1, "error": "feature extraction failed: boom"}}
    ev = dr.evaluator("mcd_f0", MCD, PROV, {}, {})
    obs = dr.to_observations(its, p, "mcd_f0", ev, res)
    assert len(obs) == 12 and all(not observation.validate(o) for o in obs)
    b = {(o["item"], o["measure"]): o for o in obs}
    assert b[("x/0", "mcd")]["status"] == "MEASURED" and b[("x/0", "mcd")]["unit"] == "dB"
    assert b[("x/0", "f0_corr")]["status"] == "ABSTAINED" and b[("x/0", "f0_rmse")]["status"] == "ABSTAINED"
    assert b[("x/1", "mcd")]["status"] == "ERROR" and b[("x/2", "mcd")]["status"] == "ABSTAINED"
    assert b[("x/3", "f0_rmse")]["status"] == "ERROR"
    assert ev["name"] == "mcd_f0:exactdtw" and ev["alignment"]["exact"] is True and ev["role"] == "reference"
    spk = dr.evaluator("speaker", SPK, PROV, {}, {})
    assert spk["name"] == "stit-direct:speaker" and spk["weights_sha256"] and spk["licence"] == LIC


def fake_world(x, fs, p):
    """numpy stand-in for the WORLD analysis: frame energies and a fake cepstrum."""
    n = int(fs * p["mcep_shift"] / 1000)
    k = len(x) // n
    fr = x[:k * n].reshape(k, n)
    spec = np.abs(np.fft.rfft(fr, axis=1))[:, :40] + 1e-6
    pw = np.mean(fr ** 2, axis=1) + 1e-12
    f0 = np.where(pw > pw.mean() / 10, 100 + 50 * pw / pw.max(), 0)
    return {"mcep": np.log(spec), "npow": 10 * np.log10(pw / pw.mean()), "f0": f0}


def test_main_reuses_reference_features_across_runs(tmp_path, monkeypatch):
    pytest.importorskip("librosa")                # exact DTW: the runner's optional extras
    pytest.importorskip("scipy")
    import soundfile as sf
    monkeypatch.setattr(dr, "world_features", fake_world)
    rng = np.random.default_rng(0)
    t = np.arange(32000) / 16000
    ref = 0.3 * rng.standard_normal(32000) * (0.55 + 0.45 * np.sin(2 * np.pi * 3 * t))
    sf.write(str(tmp_path / "ref.wav"), ref.astype(np.float32), 16000)
    for c in range(2):
        sf.write(str(tmp_path / f"g{c}.wav"), (ref * (0.9 - 0.1 * c)).astype(np.float32), 16000)
        it = {"item": "x/0", "system": f"ckpt{c}", "lang": "en", "audio": str(tmp_path / f"g{c}.wav"),
              "ref_audio": str(tmp_path / "ref.wav")}
        (tmp_path / f"ckpt{c}.jsonl").write_text(json.dumps(it) + "\n")
    (tmp_path / "cfg.json").write_text(json.dumps({"schema": "stit.versa_whitelist/1", "metrics": [MCD]}))
    (tmp_path / "prov.json").write_text(json.dumps(PROV))
    common = ["--config", str(tmp_path / "cfg.json"), "--provenance", str(tmp_path / "prov.json"), "--metrics",
              "mcd_f0", "--features", str(tmp_path / "feat"), "--min-available-gb", "0"]
    for c in range(2):
        assert dr.main(common + ["--items", str(tmp_path / f"ckpt{c}.jsonl"), "--out", str(tmp_path / f"o{c}.jsonl"),
                                 "--work-dir", str(tmp_path / f"w{c}")]) == 0
    s0, s1 = (json.loads((tmp_path / f"w{c}" / "summary.json").read_text())["passes"]["mcd_f0"] for c in range(2))
    assert (s0["computed"], s0["reused"]) == (2, 0) and (s1["computed"], s1["reused"]) == (1, 1)
    obs = [json.loads(x) for x in (tmp_path / "o1.jsonl").read_text().splitlines()]
    assert [o["status"] for o in obs] == ["MEASURED"] * 3 and obs[0]["evaluator"]["name"] == "mcd_f0:exactdtw"
    assert dr.main(common + ["--items", str(tmp_path / "ckpt0.jsonl"), "--out", str(tmp_path / "o0.jsonl"),
                             "--work-dir", str(tmp_path / "w9")]) == 3          # existing --out: refused
    assert sys.modules.get("pyworld") is None


def test_dio_backend_has_its_own_identity_features_and_role():
    libs = {"numpy": "2", "scipy": "1", "pyworld": "0.3", "pysptk": "1"}
    h, d = (dr.evaluator("mcd_f0", MCD, PROV, libs, {}, b) for b in ("harvest", "dio"))
    assert (h["name"], d["name"]) == ("mcd_f0:exactdtw", "mcd_f0:exactdtw:dio")
    assert d["role"] == "screening" and d["config_sha256"] != h["config_sha256"] and d["alignment"] == h["alignment"]
    assert observation.evaluator_id(h) != observation.evaluator_id(d)
    fh, fd = (dr.feature_identity("mcd_f0", MCD, PROV, libs, b) for b in ("harvest", "dio"))
    assert dr.feature_key("world_mcep", "aa", 16000, 16000, fh) != dr.feature_key("world_mcep", "aa", 16000, 16000, fd)
    assert fd["f0"]["f0"] == "dio+stonemask" and fd["f0"]["allowed_range"] == 0.1
    with pytest.raises(Exception, match="f0-backend"):
        dr.mcd_params(MCD, "yin")


def test_exact_dtw_scores_are_never_calibrated_with_approximate_ones():
    vr = dr.vr                                                     # the sibling VERSA runner
    libs = {}
    exact = dr.evaluator("mcd_f0", MCD, PROV, libs, {})
    approx = vr.evaluator(MCD, PROV)
    assert approx["name"] == "versa:mcd_f0:fastdtw" and approx["alignment"]["exact"] is False
    assert approx["role"] == "parity_check"
    legacy = {k: v for k, v in approx.items() if k not in ("alignment", "role")}
    legacy["name"] = "versa:mcd_f0"                                # observations written before increment 4
    tests = {"real_speech": {"pass": True}}
    reg = calibration.registry([calibration.cell(e, "mcd", tests, lang="en") for e in (exact, approx, legacy)])
    assert calibration.lookup(reg, exact, "mcd", ["real_speech"], lang="en")[0]
    for ev, why in ((approx, "parity-check"), (legacy, "no declared alignment")):
        ok, cell, reason = calibration.lookup(reg, ev, "mcd", ["real_speech"], lang="en")
        assert not ok and cell is None and why in reason
    no_role = dict(approx, role=None)                             # approximate even without the role
    assert "approximate alignment" in calibration.lookup(reg, no_role, "f0_rmse", ["real_speech"], lang="en")[2]
    relabelled = dict(exact, alignment={"method": "exact_dtw", "exact": True, "impl": "other"})
    assert "another version" in calibration.lookup(reg, relabelled, "mcd", ["real_speech"], lang="en")[2]
    spk = dr.evaluator("speaker", SPK, PROV, libs, {})            # not an aligned measure: no alignment needed
    reg2 = calibration.registry([calibration.cell(spk, "spk_similarity", tests, condition="c")])
    assert calibration.lookup(reg2, spk, "spk_similarity", ["real_speech"], condition="c")[0]
    assert observation.evaluator_id(exact) != observation.evaluator_id(approx)


def test_parity_sample_is_order_free_and_summary_flags_differences():
    its = [{"item": f"x/{i}"} for i in range(10)]
    a = dr.parity_sample(its, list(range(10)), 3)
    assert len(a) == 3 and a == dr.parity_sample(its, list(range(10))[::-1], 3)
    zero = {k: 0.0 for k in dr.PARITY_TOL}
    ok = dr.parity_summary([{"idx": 0, "max_abs": zero}, {"idx": 1, "max_abs": dict(zero, mcep=1e-12)}])
    assert ok["pass"] and ok["compared"] == 2 and not ok["exceeds"]
    bad = dr.parity_summary([{"idx": 0, "max_abs": dict(zero, mcd=0.2)}])
    assert not bad["pass"] and bad["exceeds"] == ["mcd"]
    assert not dr.parity_summary([{"idx": 0, "max_abs": zero}, {"idx": 1, "error": "x"}])["pass"]
    assert not dr.parity_summary([])["pass"]


def test_parity_needs_the_harvest_backend(tmp_path):
    (tmp_path / "cfg.json").write_text(json.dumps({"schema": "stit.versa_whitelist/1", "metrics": [MCD]}))
    (tmp_path / "prov.json").write_text(json.dumps(PROV))
    (tmp_path / "i.jsonl").write_text("")
    args = ["--items", str(tmp_path / "i.jsonl"), "--out", str(tmp_path / "o.jsonl"), "--config",
            str(tmp_path / "cfg.json"), "--provenance", str(tmp_path / "prov.json"), "--work-dir", str(tmp_path / "w"),
            "--metrics", "mcd_f0", "--min-available-gb", "0", "--versa-parity", "2"]
    assert dr.main(args + ["--f0-backend", "dio"]) == 3
    assert not (tmp_path / "w").exists()
