#!/usr/bin/env python3
"""VERSA runner for STIT: score a STIT items file with a whitelisted VERSA config, write ``stit.observation/1``.

RESEARCH PROTOTYPE, optional (docs/research/evaluation-slice.md, "External evaluators: runners"). STIT never imports
VERSA or a model: this script runs in VERSA's own environment, calls VERSA's scorer as a subprocess, and converts
its per-utterance JSON lines into observations. It uses the standard library only.

    python versa_runner.py --items items.jsonl --out observations.jsonl \\
        --config versa_whitelist.json --provenance provenance.json --work-dir WORK [--weights-dir DIR]

    items.jsonl: {"item", "system", "lang", "condition", "audio", "ref_text"?, "prompt_audio"?, "ref_audio"?,
                  "unit"?}

Contract (each rule has a unit test in tests/test_versa_runner.py):
- only metrics in WHITELIST run; anything else in the config is a usage error, not a silent extra;
- every (item, measure) pair of the plan gets exactly one observation: an item VERSA skipped, failed on, or wrote
  no row for is ERROR with a reason; an item that lacks an input the metric needs (no prompt_audio, no ref_text) is
  ABSTAINED with a reason; a non-finite value is ABSTAINED; nothing is dropped;
- the evaluator identity carries the VERSA version and git sha, the metric, the weights sha256 (from the
  provenance file written when the weights were fetched), the config sha256 and the licence notes of code and
  weights, kept separate;
- measures marked ``proxy`` (MOS predictors) are reported, never meant as gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "stit.observation/1"
MEASURED, ABSTAINED, ERROR = "MEASURED", "ABSTAINED", "ERROR"
COMPLETION_FIELD = "_versa_completion"          # VERSA's per-row status envelope (versa/completion.py)
NO_ROW = "VERSA wrote no row for this item (skipped: too short, constant or unreadable audio; see the VERSA log)"

# Which input each whitelisted VERSA metric needs besides the audio: None, "text" (ref_text), or a second audio
# passed to VERSA as --gt ("prompt_audio": a non-matching speaker reference; "ref_audio": a time-matching reference).
ROLES = {"vad": None, "lid": None, "pseudo_mos": None, "fwhisper_wer": "text",
         "speaker": "prompt_audio", "mcd_f0": "ref_audio"}

# ISO 639-1 (STIT items) -> the language tokens of OWSM models (ISO 639-3 in angle brackets) that count as a match.
# A macrolanguage may appear under more than one code: OWSM v4 has both <swa> and <swh> (individual Swahili).
OWSM_LANG = {"am": ("amh",), "cs": ("ces",), "de": ("deu",), "en": ("eng",), "es": ("spa",), "et": ("est",),
             "fr": ("fra",), "ha": ("hau",), "hi": ("hin",), "it": ("ita",), "ko": ("kor",), "lg": ("lug",),
             "nl": ("nld",), "pl": ("pol",), "pt": ("por",), "ru": ("rus",), "rw": ("kin",), "sw": ("swa", "swh"),
             "tr": ("tur",), "yo": ("yor",), "zu": ("zul",)}


class UsageError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- measure extraction
# Each extractor maps one VERSA row (dict) and the item to [(measure, value, unit, detail)], where value None means
# "VERSA returned nothing usable for this measure" and the reason is given in detail["reason"].

def _num(row, field):
    v = row.get(field)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _measures_vad(row, item, entry):
    segs = row.get("vad_info")
    if not isinstance(segs, list):
        return [(m, None, "s", _missing("vad_info"))
                for m in ("vad_speech_s", "vad_segments", "vad_onset_s", "vad_offset_s")]
    spans = [(float(s["start"]), float(s["end"])) for s in segs]
    out = [("vad_speech_s", round(sum(e - s for s, e in spans), 4), "s", None),
           ("vad_segments", len(spans), None, None)]
    if spans:
        out += [("vad_onset_s", round(spans[0][0], 4), "s", None), ("vad_offset_s", round(spans[-1][1], 4), "s", None)]
    else:
        out += [(m, None, "s", {"reason": "no speech detected by the VAD"}) for m in ("vad_onset_s", "vad_offset_s")]
    return out


def _parse_nbest(value):
    """VERSA's lid value: [[token, prob], ...] or [(token, prob), ...] (OWSM Speech2Language n-best)."""
    out = []
    for e in value or []:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            out.append((str(e[0]).strip("<>"), float(e[1])))
    return out


def _measures_lid(row, item, entry):
    nbest = _parse_nbest(row.get("language"))
    if not nbest:
        return [(m, None, None, _missing("language")) for m in ("lid_top1_match", "lid_top1_prob")]
    expected = OWSM_LANG.get(item.get("lang") or "", ())
    inventory = set(entry.get("inventory") or [])
    if inventory:
        expected = tuple(t for t in expected if t in inventory)
    detail = {"top1": nbest[0][0], "nbest": [[t, round(p, 4)] for t, p in nbest]}
    if not expected:
        reason = f"language {item.get('lang')!r} is not in the LID model's inventory"
        return [("lid_top1_match", None, None, dict(detail, reason=reason)),
                ("lid_top1_prob", round(nbest[0][1], 4), None, detail)]
    return [("lid_top1_match", nbest[0][0] in expected, None, dict(detail, expected=list(expected))),
            ("lid_top1_prob", round(nbest[0][1], 4), None, detail)]


def _measures_wer(row, item, entry, prefix="fwhisper"):
    out = []
    for unit in ("wer", "cer"):
        k = f"{prefix}_{unit}_"
        d, s, e, i = (_num(row, k + op) for op in ("delete", "replace", "equal", "insert"))
        if None in (d, s, e, i):
            out.append((f"asr_{unit}", None, None, _missing(k + "*")))
            continue
        n = d + s + e
        if n == 0:
            out.append((f"asr_{unit}", None, None, {"reason": "the cleaned reference text is empty"}))
            continue
        out.append((f"asr_{unit}", round((d + s + i) / n, 6), None,
                    {"ref_len": int(n), "sub": int(s), "del": int(d), "ins": int(i)}))
    return out


def _missing(field):
    """A field a successful VERSA row should carry but does not: a contract mismatch, reported as ERROR."""
    return {"reason": f"field {field!r} missing or not numeric in VERSA's row", "error": True}


def _measures_fields(fields, unit=None):
    def f(row, item, entry):
        out = []
        for m, src in fields:
            v = row.get(src)
            if isinstance(v, float) and not math.isfinite(v):
                out.append((m, v, unit, None))                  # non-finite: ABSTAINED by convert()
            else:
                out.append((m, _num(row, src), unit, None if _num(row, src) is not None else _missing(src)))
        return out
    return f


EXTRACT = {
    "vad": _measures_vad,
    "lid": _measures_lid,
    "fwhisper_wer": _measures_wer,
    "speaker": _measures_fields([("spk_similarity", "spk_similarity")]),
    "mcd_f0": _measures_fields([("mcd", "mcd"), ("f0_corr", "f0corr"), ("f0_rmse", "f0rmse")]),
    "pseudo_mos": _measures_fields([("utmos_proxy", "utmos")]),
}
MEASURES = {"vad": ["vad_speech_s", "vad_segments", "vad_onset_s", "vad_offset_s"],
            "lid": ["lid_top1_match", "lid_top1_prob"],
            "fwhisper_wer": ["asr_wer", "asr_cer"],
            "speaker": ["spk_similarity"],
            "mcd_f0": ["mcd", "f0_corr", "f0_rmse"],
            "pseudo_mos": ["utmos_proxy"]}


# --------------------------------------------------------------------------------------------- pure planning
def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_items(lines) -> list:
    """Items from JSONL lines; raises UsageError on a missing field or a duplicate item (pure)."""
    items, seen = [], set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        it = json.loads(line)
        for k in ("item", "system", "lang", "audio"):
            if not isinstance(it.get(k), str) or not it[k]:
                raise UsageError(f"items line {n}: {k} must be a non-empty string")
        if (it["item"], it["system"]) in seen:
            raise UsageError(f"items line {n}: duplicate item {it['item']!r} for system {it['system']!r}")
        seen.add((it["item"], it["system"]))
        items.append(it)
    return items


def check_config(cfg: dict) -> list:
    """The metric entries of a whitelist config; unknown or duplicated metrics are a UsageError (pure)."""
    if cfg.get("schema") != "stit.versa_whitelist/1":
        raise UsageError("config schema must be stit.versa_whitelist/1")
    entries, names = cfg.get("metrics") or [], set()
    for e in entries:
        name = (e.get("versa") or {}).get("name")
        if name not in ROLES:
            raise UsageError(f"metric {name!r} is not whitelisted in this runner ({sorted(ROLES)})")
        if name in names:
            raise UsageError(f"metric {name!r} configured twice")
        if not (e.get("licence") or {}).get("code") or not (e.get("licence") or {}).get("weights"):
            raise UsageError(f"metric {name!r} needs licence notes for code and for weights")
        names.add(name)
    if not entries:
        raise UsageError("config has no metrics")
    return entries


def expand(value, weights_dir: str | None):
    """Replace ${WEIGHTS} in string config values (recursively) (pure)."""
    if isinstance(value, str):
        if "${WEIGHTS}" in value:
            if not weights_dir:
                raise UsageError("config uses ${WEIGHTS} but no --weights-dir was given")
            return value.replace("${WEIGHTS}", weights_dir)
        return value
    if isinstance(value, dict):
        return {k: expand(v, weights_dir) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, weights_dir) for v in value]
    return value


def plan(items: list, entries: list, exists=os.path.isfile) -> list:
    """Passes: [{"role", "entries", "keys": {key: item index}, "abstain": {idx: reason}, "error": {idx: reason}}].

    One VERSA invocation per input role, because VERSA takes one --gt per run. Keys are generated (k000000...) so
    item ids with spaces or slashes never reach VERSA's scp parser. An item without the input a metric needs is
    ABSTAINED; an audio path that does not exist or cannot be written to an scp line is ERROR before VERSA runs,
    because one unreadable file stops VERSA's whole invocation (pure given ``exists``)."""
    by_role = {}
    for e in entries:
        by_role.setdefault(ROLES[e["versa"]["name"]], []).append(e)
    passes = []
    for role in sorted(by_role, key=lambda r: (r is not None, r or "")):
        keys, abstain, error = {}, {}, {}
        field = {"text": "ref_text"}.get(role, role)
        for idx, it in enumerate(items):
            if role is not None and not (isinstance(it.get(field), str) and it[field].strip()):
                abstain[idx] = f"input missing: {field}"
                continue
            bad = None
            for f in ("audio",) + ((role,) if role not in (None, "text") else ()):
                if any(c.isspace() for c in it[f]):
                    bad = f"{f} path contains whitespace, which VERSA's scp format cannot carry"
                elif not exists(it[f]):
                    bad = f"{f} file not found"
                if bad:
                    break
            if bad:
                error[idx] = bad
            else:
                keys[f"k{idx:06d}"] = idx
        passes.append({"role": role, "entries": by_role[role], "keys": keys, "abstain": abstain, "error": error})
    return passes


def versa_inputs(p: dict, items: list) -> dict:
    """The text of pred.scp / gt.scp / text for one pass (pure)."""
    pred = "".join(f"{k} {items[i]['audio']}\n" for k, i in p["keys"].items())
    out = {"pred.scp": pred}
    if p["role"] == "text":
        out["text"] = "".join(f"{k} {' '.join(items[i]['ref_text'].split())}\n" for k, i in p["keys"].items())
    elif p["role"]:
        out["gt.scp"] = "".join(f"{k} {items[i][p['role']]}\n" for k, i in p["keys"].items())
    return out


def evaluator(entry: dict, prov: dict) -> dict:
    """The STIT evaluator identity of one VERSA metric (pure)."""
    name = entry["versa"]["name"]
    versa = prov.get("versa") or {}
    w = (prov.get("weights") or {}).get(name) or {}
    files = w.get("files") or {}
    wsha = None
    if files:
        wsha = sha256_json({"files": {k: v["sha256"] for k, v in sorted(files.items())}})
    ev = {"name": f"versa:{name}",
          "version": f"{versa.get('version', '?')}+g{(versa.get('git_sha') or '?')[:12]}",
          "weights_sha256": wsha,
          "config_sha256": sha256_json(entry["versa"]),
          "upstream": {"tool": "versa", "versa_git_sha": versa.get("git_sha"), "metric": name,
                       "model": entry.get("model"), "model_revision": w.get("revision")},
          "licence": dict(entry["licence"])}
    if entry.get("proxy"):
        ev["role"] = "proxy"
    return ev


def _obs(item: dict, ev: dict, measure: str, value, status: str, reason: str = "", unit=None, detail=None) -> dict:
    o = {"schema": SCHEMA, "item": item["item"], "system": item["system"], "evaluator": ev, "measure": measure,
         "value": value, "unit": unit, "status": status, "reason": reason,
         "scope": {"lang": item.get("lang"), "feature": None, "condition": item.get("condition")}}
    if item.get("unit") is not None:
        o["scope"]["unit"] = item["unit"]
    if detail:
        o["detail"] = detail
    return o


def _finite(v) -> bool:
    return isinstance(v, bool) or (isinstance(v, (int, float)) and math.isfinite(v))


def convert(items: list, p: dict, rows: list, prov: dict, pass_error="") -> list:
    """Observations for one pass from VERSA's JSONL rows (pure). ``pass_error`` describes a failed invocation:
    a string for every item without a row, or {key: reason} (items isolated as the cause of a crash).

    Every item of the pass gets one observation per measure of every metric in it (MEASURED / ABSTAINED / ERROR)."""
    by_key = {}
    for r in rows:
        if isinstance(r, dict) and r.get("key") in p["keys"]:
            by_key[r["key"]] = r
    out = []
    for e in p["entries"]:
        name, ev = e["versa"]["name"], evaluator(e, prov)
        per = {}                                               # item index -> its observations of this metric
        for idx, why in sorted(p["abstain"].items()):
            per[idx] = [_obs(items[idx], ev, m, None, ABSTAINED, why) for m in MEASURES[name]]
        for idx, why in sorted((p.get("error") or {}).items()):
            per[idx] = [_obs(items[idx], ev, m, None, ERROR, why) for m in MEASURES[name]]
        for key, idx in p["keys"].items():
            per[idx] = _convert_row(items[idx], e, ev, by_key.get(key), key, pass_error)
        for idx in sorted(per):
            out += per[idx]
    return out


def _convert_row(it: dict, e: dict, ev: dict, row, key: str, pass_error) -> list:
    """The observations of one metric on one item from its VERSA row (None: no row) (pure)."""
    name = e["versa"]["name"]
    if row is None:
        why = (pass_error.get(key, "") if isinstance(pass_error, dict) else pass_error) or NO_ROW
        return [_obs(it, ev, m, None, ERROR, why) for m in MEASURES[name]]
    status = (((row.get(COMPLETION_FIELD) or {}).get("metrics") or {}).get(name) or {})
    st = status.get("status")
    if st == "abstained":
        return [_obs(it, ev, m, None, ABSTAINED, "VERSA: the metric abstained on this item") for m in MEASURES[name]]
    if st != "success":
        err = status.get("error") or ""
        why = f"VERSA status {st or 'missing'}" + (f" ({status.get('error_category')}): {err}" if err else "")
        return [_obs(it, ev, m, None, ERROR, why[:400]) for m in MEASURES[name]]
    got = {m: (v, u, d) for m, v, u, d in EXTRACT[name](row, it, e)}
    out = []
    for m in MEASURES[name]:
        v, u, d = got.get(m, (None, None, _missing(m)))
        detail = {k: x for k, x in (d or {}).items() if k not in ("reason", "error")} or None
        if v is None and (d or {}).get("error"):
            out.append(_obs(it, ev, m, None, ERROR, d["reason"], u))
        elif v is None:
            out.append(_obs(it, ev, m, None, ABSTAINED, (d or {}).get("reason", "no value"), u, detail))
        elif not _finite(v):
            out.append(_obs(it, ev, m, None, ABSTAINED, f"non-finite value from VERSA ({v})", u, detail))
        else:
            out.append(_obs(it, ev, m, v, MEASURED, "", u, detail))
    return out


def read_jsonl(text: str) -> list:
    """Rows of a JSONL text; a truncated or invalid line is skipped (its item then becomes ERROR) (pure)."""
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def coverage(obs: list) -> dict:
    """{measure: {status: n}} and per language, for the run summary (pure)."""
    out = {}
    for o in obs:
        m = out.setdefault(o["measure"], {"total": {}, "by_lang": {}})
        m["total"][o["status"]] = m["total"].get(o["status"], 0) + 1
        bl = m["by_lang"].setdefault(o["scope"]["lang"], {})
        bl[o["status"]] = bl.get(o["status"], 0) + 1
    return out


# --------------------------------------------------------------------------------------------- side effects
def next_attempt(keys: list, rows: list) -> tuple:
    """After a crashed invocation: (culprit key, keys still to score) (pure).

    VERSA scores the scp in order and flushes each row, so the first key without a row is the one it died on."""
    done = {r.get("key") for r in rows if isinstance(r, dict)}
    left = [k for k in keys if k not in done]
    return (left[0], left[1:]) if left else (None, [])


def _log_tail(path: Path, n: int = 3) -> str:
    try:
        lines = [x.strip() for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return ""
    return " | ".join(lines[-n:])[-300:]


def run_pass(p: dict, items: list, work: Path, weights_dir, python: str, timeout: int, max_attempts: int = 5):
    """Write VERSA's inputs and config, run the scorer, return (rows, errors {key: reason}, timing).

    A crash is isolated: the item VERSA died on becomes ERROR with the log tail, and the remaining items are
    scored in a new invocation (at most ``max_attempts``); whatever is left after that is ERROR too."""
    d = work / f"pass_{p['role'] or 'audio'}"
    d.mkdir(parents=True, exist_ok=False)
    cfg = [expand(e["versa"], weights_dir) for e in p["entries"]]
    (d / "score_config.yaml").write_text(json.dumps(cfg, indent=1), encoding="utf-8")   # JSON is valid YAML
    keys, rows, errors, walls, blind = list(p["keys"]), [], {}, [], []
    for attempt in range(max_attempts):
        if not keys:
            break
        a = d / f"attempt{attempt}"
        a.mkdir()
        sub = dict(p, keys={k: p["keys"][k] for k in keys})
        for fname, text in versa_inputs(sub, items).items():
            (a / fname).write_text(text, encoding="utf-8")
        cmd = [python, "-m", "versa.bin.scorer", "--score_config", str(d / "score_config.yaml"),
               "--pred", str(a / "pred.scp"), "--output_file", str(a / "scores.jsonl"), "--io", "soundfile",
               "--cache_folder", str(work / "versa_cache")]
        if (a / "gt.scp").exists():
            cmd += ["--gt", str(a / "gt.scp")]
        if (a / "text").exists():
            cmd += ["--text", str(a / "text")]
        t0 = time.time()
        with open(a / "versa.log", "w", encoding="utf-8") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        walls.append(round(time.time() - t0, 2))
        got = read_jsonl((a / "scores.jsonl").read_text(encoding="utf-8")) if (a / "scores.jsonl").exists() else []
        rows += got
        if rc == 0:
            break
        tail = _log_tail(a / "versa.log")
        if not got and blind:
            # two invocations in a row died before their first row: the metric itself fails (load error, missing
            # dependency), not an item. The presumed culprit of the previous row-less invocation and every item
            # still pending get that reason.
            for k in blind + keys:
                errors[k] = f"VERSA invocation failed before scoring any item (rc {rc}): {tail}"
            keys = []
            break
        culprit, keys = next_attempt(keys, got)
        if culprit is None:
            break
        errors[culprit] = f"VERSA scorer exited with {rc} on this item: {tail}"
        blind = [] if got else [culprit]
    for k in keys:
        if k not in {r.get("key") for r in rows}:
            errors.setdefault(k, f"not scored: VERSA kept failing after {max_attempts} invocations")
    return rows, errors, {"wall_s": round(sum(walls), 2), "invocations": walls, "n": len(p["keys"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, help="stit.versa_whitelist/1 JSON")
    ap.add_argument("--provenance", required=True, help="VERSA git sha + weights sha256 (written at fetch time)")
    ap.add_argument("--work-dir", required=True, help="new directory for VERSA inputs, logs and raw scores")
    ap.add_argument("--weights-dir", default=None, help="value of ${WEIGHTS} in the config")
    ap.add_argument("--python", default=sys.executable, help="interpreter of VERSA's environment")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per VERSA invocation")
    ap.add_argument("--only", default=None, help="comma-separated metric names to run from the config")
    a = ap.parse_args(argv)
    try:
        items = load_items(Path(a.items).read_text(encoding="utf-8").splitlines())
        entries = check_config(json.loads(Path(a.config).read_text(encoding="utf-8")))
        if a.only:
            keep = set(a.only.split(","))
            unknown = keep - {e["versa"]["name"] for e in entries}
            if unknown:
                raise UsageError(f"--only names metrics not in the config: {sorted(unknown)}")
            entries = [e for e in entries if e["versa"]["name"] in keep]
        prov = json.loads(Path(a.provenance).read_text(encoding="utf-8"))
        work, out = Path(a.work_dir), Path(a.out)
        if work.exists() or out.exists():
            raise UsageError("--work-dir and --out must be new paths (nothing is overwritten)")
    except (UsageError, OSError, json.JSONDecodeError) as e:
        print(f"usage error: {e}", file=sys.stderr)
        return 3
    work.mkdir(parents=True)
    obs, timings = [], {}
    for p in plan(items, entries):
        rows, err, timing = run_pass(p, items, work, a.weights_dir, a.python, a.timeout)
        timings[p["role"] or "audio"] = dict(timing, metrics=[e["versa"]["name"] for e in p["entries"]])
        obs += convert(items, p, rows, prov, err)
    out.write_text("".join(json.dumps(o, sort_keys=True, ensure_ascii=False) + "\n" for o in obs), encoding="utf-8")
    summary = {"items": len(items), "observations": len(obs), "passes": timings, "coverage": coverage(obs)}
    (work / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({"observations": len(obs), "passes": timings}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
