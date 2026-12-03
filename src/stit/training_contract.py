"""Prompt-target training contract of a voice-prompted TTS manifest (EXPERIMENTAL; stdlib + numpy / soundfile).

A voice-prompted backbone is trained with a PROMPT (the voice it must continue) and a TARGET (what it must say). The
contract this module checks, row by row, is the one such backbones are usually trained with: the prompt is the START
of a recording (a few seconds) and the target is the REST of that same recording (a continuation), or the prompt is
an independent recording of the same speaker. A row whose prompt IS its target (same file, same content, or a
prompt interval inside the target interval) teaches the model to copy the prompt instead of continuing it; mixed
into replay rows of an adaptation run, such rows damaged the languages that carried them (docs/
case-study-replay-prompt-contract.md, root cause PROBABLE).

Relation classes (one per row):

    overlapping               prompt and target are the same audio, or their intervals overlap
    continuation              same recording, the prompt ends before the target starts (prompt = start, target = rest)
    independent_same_speaker  another recording, same speaker (both speaker ids known and equal)
    different_speaker         another recording, another speaker
    reversed_segments         same recording, disjoint intervals, but the prompt comes AFTER the target
    no_prompt                 the row names no prompt (the trainer chooses one, or the row is unconditioned)
    unknown                   the inputs do not decide (missing interval or speaker fields): never a pass

What each class means for a decision depends on the POLICY (``backbone``: training a backbone or an adapter on it;
``evaluation``: an evaluation manifest, where a different-speaker prompt is legitimate). Further checks: continuation
boundaries (gap, prompt duration, target duration; a cut inside speech is an ENERGY ESTIMATE when audio is read),
target transcript consistency (HEURISTICS: they flag, they never fail), speaker identity, and the composition of
every role (e.g. replay) by language and class: a role in which some languages are ``overlapping`` and others are not
is flagged explicitly, because that is the shape of the defect this module was written for.

Manifest-only mode (``audio=False``) reads no audio: content identity (two paths, same bytes), target durations taken
from the file, and the cut-in-speech estimate are then NOT MEASURED and reported as such (a WARNING, never a pass).
Nothing here writes to the dataset.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from . import __version__
from .manifest import merge_findings, path_base_findings
from .verdict import FAIL, INFO, NOT_MEASURED, PASS, WARNING, Finding, overall

NAME, VERSION = "training_contract", "1"
CLASSES = ("overlapping", "continuation", "independent_same_speaker", "different_speaker", "reversed_segments",
           "no_prompt", "unknown")
POLICIES = {
    "backbone": {"overlapping": FAIL, "continuation": PASS, "independent_same_speaker": PASS,
                 "different_speaker": FAIL, "reversed_segments": WARNING, "no_prompt": INFO, "unknown": NOT_MEASURED},
    "evaluation": {"overlapping": FAIL, "continuation": PASS, "independent_same_speaker": PASS,
                   "different_speaker": INFO, "reversed_segments": WARNING, "no_prompt": INFO,
                   "unknown": NOT_MEASURED},
}
FIELDS = {
    "target": ("filename", "audio", "audio_path", "path"),
    "prompt": ("prompt_audio", "prompt_path", "prompt"),
    "speaker": ("speaker", "speaker_id"),
    "prompt_speaker": ("prompt_speaker", "prompt_speaker_id"),
    "language": ("language", "lang"),
    "transcript": ("ipa", "text", "transcript"),
    "prompt_transcript": ("prompt_ipa", "prompt_text"),
    "prompt_start": ("prompt_start",),
    "prompt_end": ("prompt_end",),
    "prompt_duration": ("prompt_duration",),
    "target_start": ("target_start", "start"),
    "target_end": ("target_end",),
    "duration": ("duration", "target_duration"),
    "self_prompt": ("self_prompt",),
    "role": ("role",),
    "id": ("id", "utt_id", "item"),
}
CFG = {"tol_s": 0.02, "max_gap_s": 1.0, "prompt_s": [2.0, 10.0], "min_target_s": 0.5, "rate_factor": 1.6,
       "rate_min_rows": 8, "cut_window_s": 0.04, "duration_slack_s": 0.05}
OUTCOME = {PASS: "PASS", INFO: "PASS", WARNING: "WARN", FAIL: "FAIL", NOT_MEASURED: "INCONCLUSIVE"}
HEURISTIC = "HEURISTIC (transcript consistency; flags rows to read, never fails them)"


def fields(overrides: dict | None = None) -> dict:
    """The field-name table: defaults, with ``{key: "name"|"a|b"|[names]}`` overrides (pure)."""
    out = dict(FIELDS)
    for k, v in (overrides or {}).items():
        if k not in FIELDS:
            raise ValueError(f"unknown contract field {k!r}; known: {', '.join(FIELDS)}")
        out[k] = tuple(v) if isinstance(v, (list, tuple)) else tuple(str(v).split("|"))
    return out


def _get(d: dict, names: tuple):
    for n in names:
        if n in d and d[n] not in (None, ""):
            return d[n]
    return None


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _truthy(v) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() in ("1", "true", "yes")) or v == 1


def _resolve(p: str | None, base: Path) -> str | None:
    if not p:
        return None
    return os.path.normpath(p if Path(p).is_absolute() else str(base / p))


def _norm_text(t) -> str:
    return " ".join(str(t or "").split())


def _units(text: str) -> int:
    from .segmentation import segments
    return len(segments(text))


def parse(path: str, fmap: dict | None = None) -> tuple:
    """(rows, findings) of a JSONL manifest: one dict per row with the contract fields resolved (reads the file)."""
    F = fields(fmap)
    base = Path(path).resolve().parent
    rows, fs = [], []
    with open(path, encoding="utf-8") as f:
        for i, text in enumerate(f, 1):
            if not text.strip():
                continue
            try:
                d = json.loads(text)
            except json.JSONDecodeError as e:
                fs.append(Finding("schema.json", FAIL, f"line {i}: not valid JSON ({e.msg})", "fix the line",
                                  examples=[i]))
                continue
            if not isinstance(d, dict):
                fs.append(Finding("schema.json", FAIL, f"line {i}: not a JSON object", "one object per line",
                                  examples=[i]))
                continue
            tgt = _get(d, F["target"])
            if tgt is None:
                fs.append(Finding("schema.target", FAIL, f"line {i}: no target audio field ({'/'.join(F['target'])})",
                                  "name the target audio field with --fields target=NAME", examples=[i]))
                continue
            pr = _get(d, F["prompt"])
            r = {"line": i, "id": _get(d, F["id"]), "target_path": str(tgt), "target": _resolve(str(tgt), base),
                 "prompt_path": None if pr is None else str(pr), "prompt": _resolve(None if pr is None else str(pr),
                                                                                    base),
                 "speaker": _get(d, F["speaker"]), "prompt_speaker": _get(d, F["prompt_speaker"]),
                 "lang": str(_get(d, F["language"]) or "unknown"), "role": str(_get(d, F["role"]) or "all"),
                 "transcript": _get(d, F["transcript"]), "prompt_transcript": _get(d, F["prompt_transcript"]),
                 "self_prompt": _truthy(_get(d, F["self_prompt"])),
                 "self_prompt_declared": _get(d, F["self_prompt"]) is not None}
            for k in ("prompt_start", "prompt_end", "prompt_duration", "target_start", "target_end", "duration"):
                r[k] = _num(_get(d, F[k]))
            rows.append(r)
    entries = [(r["line"], r["target_path"]) for r in rows] + \
              [(r["line"], r["prompt_path"]) for r in rows if r["prompt_path"]]
    fs += path_base_findings(entries, base)
    return rows, fs


# ------------------------------------------------------------------------------------------------ audio facts
class Audio:
    """Cached audio facts (seconds, sha256, speech mask) per resolved path; ``enabled=False`` reads nothing."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._info, self._hash, self._mask = {}, {}, {}
        self.problems: dict = {}

    def seconds(self, p: str):
        if not self.enabled or p is None:
            return None
        if p not in self._info:
            from .audio import info
            try:
                self._info[p] = info(p)["seconds"]
            except Exception as e:                       # noqa: BLE001 - reported as an integrity finding
                self._info[p] = None
                self.problems[p] = "missing" if not Path(p).exists() else f"unreadable ({type(e).__name__})"
        return self._info[p]

    def sha256(self, p: str):
        if not self.enabled or p is None or self.seconds(p) is None:
            return None
        if p not in self._hash:
            from .report import sha256_file
            self._hash[p] = sha256_file(p)
        return self._hash[p]

    def in_speech(self, p: str, t: float, window: float):
        """True when every 20 ms frame within ``window`` of ``t`` is above the energy floor (an ESTIMATE)."""
        if not self.enabled or self.seconds(p) is None:
            return None
        if p not in self._mask:
            from .audio import FRAME_SEC, read_window, speech_mask
            x, sr = read_window(p, 0.0, None)
            self._mask[p] = (speech_mask(x, sr), FRAME_SEC)
        m, fr = self._mask[p]
        a, b = int(max(0.0, t - window) / fr), int((t + window) / fr) + 1
        seg = m[a:min(b, len(m))]
        return bool(len(seg) and seg.all())


# ------------------------------------------------------------------------------------------------ classification
def _same_recording(r: dict, A: Audio) -> tuple:
    """(same: bool, how) for a row's prompt and target."""
    if r["prompt"] is None:
        return (True, "self_prompt declared, no prompt path: the prompt is the target recording") \
            if r["self_prompt"] else (False, "")
    if r["prompt"] == r["target"]:
        return True, "same path"
    if A.enabled and Path(r["prompt"]).exists() and Path(r["target"]).exists():
        try:
            if os.path.samefile(r["prompt"], r["target"]):
                return True, "same file (link)"
        except OSError:
            pass
        hp, ht = A.sha256(r["prompt"]), A.sha256(r["target"])
        if hp is not None and hp == ht:
            return True, "same content (sha256) under different paths"
    return False, ""


def _intervals(r: dict, A: Audio, tol: float) -> dict:
    """The prompt and target intervals of a same-recording row (None where unknown)."""
    ps = r["prompt_start"] if r["prompt_start"] is not None else 0.0
    pe = r["prompt_end"]
    if pe is None and r["prompt_duration"] is not None:
        pe = ps + r["prompt_duration"]
    ts, te = r["target_start"], r["target_end"]
    if ts is None and (r["duration"] is not None or te is not None):
        ts = 0.0                                      # stit convention: no start = the recording's start
    if ts is not None and te is None and r["duration"] is not None:
        te = ts + r["duration"]
    file_s = A.seconds(r["target"])
    open_end = False
    if ts is not None and te is None:
        te, open_end = (file_s, False) if file_s is not None else (math.inf, True)
    return {"prompt": [ps, pe], "target": [ts, te], "target_open_end": open_end, "file_s": file_s}


def classify(r: dict, rows_by_target: dict, A: Audio, cfg: dict) -> dict:
    """Relation class and boundary facts of one row (reads audio only when ``A.enabled``)."""
    tol = cfg["tol_s"]
    out = {"line": r["line"], "id": r["id"], "lang": r["lang"], "role": r["role"], "target": r["target_path"],
           "prompt": r["prompt_path"], "self_prompt": r["self_prompt"] if r["self_prompt_declared"] else None}
    if r["prompt"] is None and not r["self_prompt"]:
        return dict(out, relation="no_prompt", reason="the row names no prompt")
    same, how = _same_recording(r, A)
    if r["self_prompt_declared"] and r["self_prompt"] and not same:
        out["declared_conflict"] = "self_prompt is true but prompt and target are different recordings"
    if same:
        iv = _intervals(r, A, tol)
        out.update(intervals=iv, same_recording=how)
        (ps, pe), (ts, te) = iv["prompt"], iv["target"]
        has_prompt_iv = r["prompt_end"] is not None or r["prompt_duration"] is not None
        has_target_iv = r["target_start"] is not None or r["duration"] is not None or r["target_end"] is not None
        if not has_prompt_iv and not has_target_iv:
            return dict(out, relation="overlapping", reason=f"{how}, no intervals: prompt and target are the whole "
                                                            "recording")
        if pe is None:
            return dict(out, relation="unknown", reason=f"{how}: the prompt interval is not given (prompt_end / "
                                                        "prompt_duration), so whether it overlaps the target "
                                                        "cannot be told")
        if ts is None:
            return dict(out, relation="unknown", reason=f"{how}: the target interval is not given (target_start / "
                                                        "duration), so whether the target is the rest cannot be told")
        ov = max(0.0, min(pe, te) - max(ps, ts))
        if ov > tol:
            inside = ps >= ts - tol and pe <= te + tol
            return dict(out, relation="overlapping", overlap_s=round(ov, 3),
                        reason=f"{how}: prompt [{ps:g}, {pe:g}] {'inside' if inside else 'overlaps'} target "
                               f"[{ts:g}, {'end' if math.isinf(te) else f'{te:g}'}] by {ov:.3f} s")
        if pe <= ts + tol:
            out["gap_s"] = round(ts - pe, 3)
            out["prompt_s"] = round(pe - ps, 3)
            out["target_s"] = None if math.isinf(te) else round(te - ts, 3)
            return dict(out, relation="continuation", reason=f"{how}: prompt [{ps:g}, {pe:g}] ends before target "
                                                             f"starts at {ts:g} (gap {ts - pe:.3f} s)")
        return dict(out, relation="reversed_segments", reason=f"{how}: the prompt [{ps:g}, {pe:g}] comes after the "
                                                              f"target [{ts:g}, {te:g}]")
    ps_ = r["prompt_speaker"]
    src = "prompt_speaker field"
    if ps_ is None:
        cands = {str(x["speaker"]) for x in rows_by_target.get(r["prompt"], []) if x["speaker"] is not None}
        if len(cands) == 1:
            ps_, src = cands.pop(), "the speaker of the row whose target is the prompt"
        elif len(cands) > 1:
            out["speaker_check"] = "conflicting speaker ids for the prompt recording"
    if r["speaker"] is None or ps_ is None:
        miss = [n for n, v in (("target speaker", r["speaker"]), ("prompt speaker", ps_)) if v is None]
        return dict(out, relation="unknown", speaker_check="NOT_MEASURED",
                    reason=f"another recording; {' and '.join(miss)} unknown: same speaker cannot be checked")
    if str(ps_) == str(r["speaker"]):
        return dict(out, relation="independent_same_speaker", speaker_check="same", reason=f"another recording, "
                                                                                           f"same speaker ({src})")
    return dict(out, relation="different_speaker", speaker_check="different",
                reason=f"another recording, speaker {r['speaker']} vs prompt speaker {ps_} ({src})")


# ------------------------------------------------------------------------------------------------ checks
def _boundary(c: dict, r: dict, A: Audio, cfg: dict, fs: list) -> None:
    lo, hi = cfg["prompt_s"]
    ex = f"line {c['line']}"
    if c.get("gap_s") is not None and c["gap_s"] > cfg["max_gap_s"]:
        c.setdefault("flags", []).append("boundary.gap")
        fs.append(Finding("boundary.gap", WARNING, f"{c['gap_s']} s between prompt end and target start "
                          f"(> {cfg['max_gap_s']} s): that material is neither prompt nor target",
                          "cut the target to start where the prompt ends", kind="statistical", group=c["lang"],
                          examples=[ex]))
    if c.get("prompt_s") is not None and not (lo <= c["prompt_s"] <= hi):
        c.setdefault("flags", []).append("boundary.prompt_duration")
        fs.append(Finding("boundary.prompt_duration", WARNING, f"prompt of {c['prompt_s']} s outside "
                          f"[{lo}, {hi}] s", "use the first few seconds of the recording as the prompt",
                          kind="statistical", group=c["lang"], examples=[ex]))
    if c.get("target_s") is not None and c["target_s"] < cfg["min_target_s"]:
        c.setdefault("flags", []).append("boundary.target_short")
        fs.append(Finding("boundary.target_short", WARNING, f"target of {c['target_s']} s after the prompt "
                          f"(< {cfg['min_target_s']} s)", "drop the row or shorten the prompt", kind="statistical",
                          group=c["lang"], examples=[ex]))
    if A.enabled:
        ts = c["intervals"]["target"][0]
        cut = A.in_speech(r["target"], ts, cfg["cut_window_s"])
        c["cut_in_speech_est"] = cut
        if cut:
            c.setdefault("flags", []).append("boundary.cut_in_speech_est")
            fs.append(Finding("boundary.cut_in_speech_est", WARNING, f"the prompt / target cut at {ts:g} s falls "
                              "inside speech (energy estimate, not voice activity detection)",
                              "move the cut to a pause; confirm by listening", kind="statistical", group=c["lang"],
                              examples=[ex]))


def _transcripts(cls: list, rows: list, by_target: dict, A: Audio, cfg: dict, fs: list) -> dict:
    """Heuristic transcript-consistency flags (WARNING, kind statistical, labelled HEURISTIC)."""
    stats = {"rate_rows": 0, "rate_unit": "stit.ipa-seg/1 segments per target second"}
    by_line = {r["line"]: r for r in rows}
    for c in cls:
        r = by_line[c["line"]]
        if c["relation"] in ("no_prompt", "overlapping") or not r["transcript"]:
            continue
        t = _norm_text(r["transcript"])
        pt = _norm_text(r["prompt_transcript"]) if r["prompt_transcript"] else None
        others = [x for x in by_target.get(r["prompt"] or r["target"], []) if x["line"] != r["line"]]
        if c["relation"] == "continuation":            # the full-recording row, when the manifest has one
            others = [x for x in others if (x["target_start"] or 0.0) <= (r["prompt_start"] or 0.0) + cfg["tol_s"]]
        same = pt == t or any(_norm_text(x["transcript"]) == t for x in others if x["transcript"])
        if same:
            c.setdefault("flags", []).append("transcript.same_as_prompt_heuristic")
            fs.append(Finding("transcript.same_as_prompt_heuristic", WARNING,
                              f"{HEURISTIC}: the target transcript is identical to its prompt's / prompt row's "
                              "transcript", "the transcript must describe the target segment only",
                              kind="statistical", group=c["lang"], examples=[f"line {c['line']}"]))
        elif pt and c["relation"] == "continuation" and t.startswith(pt):
            c.setdefault("flags", []).append("transcript.includes_prompt_heuristic")
            fs.append(Finding("transcript.includes_prompt_heuristic", WARNING,
                              f"{HEURISTIC}: the target transcript starts with the prompt's transcript (it seems to "
                              "describe the whole recording, not the rest)", "keep only the target segment's text",
                              kind="statistical", group=c["lang"], examples=[f"line {c['line']}"]))
        if c["relation"] == "continuation" and A.enabled and c.get("target_s") is not None:
            fsec = c["intervals"]["file_s"]
            te = c["intervals"]["target"][1]
            if fsec is not None and te is not None and te > fsec + cfg["duration_slack_s"]:
                c.setdefault("flags", []).append("transcript.duration_exceeds_recording_heuristic")
                fs.append(Finding("transcript.duration_exceeds_recording_heuristic", WARNING,
                                  f"{HEURISTIC}: target start + duration ends at {te:g} s, after the recording's "
                                  f"end ({fsec:.2f} s): the duration (and probably the transcript) describes the "
                                  "whole recording", "recompute duration and transcript for the target segment",
                                  kind="statistical", group=c["lang"], examples=[f"line {c['line']}"]))
    rates = defaultdict(list)
    for c in cls:
        r = by_line[c["line"]]
        dur = c.get("target_s")
        if dur is None and c["relation"] not in ("continuation", "overlapping"):
            dur = r["duration"] if r["duration"] is not None else A.seconds(r["target"])
        if dur and dur > 0 and r["transcript"]:
            n = _units(str(r["transcript"]))
            if n:
                c["units_per_s"] = round(n / dur, 3)
                rates[c["lang"]].append(c)
    for lg, cs in rates.items():
        if len(cs) < cfg["rate_min_rows"]:
            continue
        v = sorted(x["units_per_s"] for x in cs)
        med = v[len(v) // 2]
        stats["rate_rows"] += len(cs)
        for c in cs:
            q = c["units_per_s"] / med if med else None
            if q is not None and (q > cfg["rate_factor"] or q < 1 / cfg["rate_factor"]):
                c.setdefault("flags", []).append("transcript.rate_outlier_heuristic")
                fs.append(Finding("transcript.rate_outlier_heuristic", WARNING,
                                  f"{HEURISTIC}: {c['units_per_s']} transcript units per target second vs the "
                                  f"language median {med} (x{q:.2f}); a transcript of the whole recording on a "
                                  "shorter target gives a high rate", "check that the transcript matches the target "
                                  "segment", kind="statistical", group=lg, examples=[f"line {c['line']}"]))
    return stats


def composition(cls: list, policy: dict) -> tuple:
    """(table, findings): per role and language, counts and shares of each relation class; a role whose languages
    differ in their relation class is flagged (FAIL when one of the classes fails under the policy) (pure)."""
    tab: dict = {}
    for c in cls:
        t = tab.setdefault(c["role"], {}).setdefault(c["lang"], Counter())
        t[c["relation"]] += 1
    table, fs = [], []
    for role in sorted(tab):
        langs = tab[role]
        for lg in sorted(langs):
            n = sum(langs[lg].values())
            table.append({"role": role, "lang": lg, "n": n, **{k: langs[lg].get(k, 0) for k in CLASSES},
                          "overlapping_share": round(langs[lg].get("overlapping", 0) / n, 4)})
        if len(langs) < 2:
            continue
        with_ov = sorted(lg for lg, ct in langs.items() if ct.get("overlapping"))
        dom = {lg: ct.most_common(1)[0][0] for lg, ct in langs.items()}
        groups = defaultdict(list)
        for lg, k in sorted(dom.items()):
            groups[k].append(lg)
        if (with_ov and len(with_ov) < len(langs)) or len(groups) > 1:
            bad = any(policy.get(k) == FAIL for k in groups) or bool(with_ov and policy.get("overlapping") == FAIL)
            parts = [f"{len(v)} of {len(langs)} languages mostly {k}: {', '.join(v[:12])}"
                     + (" ..." if len(v) > 12 else "") for k, v in sorted(groups.items())]
            if with_ov and len(with_ov) < len(langs):
                parts.append(f"languages with any overlapping row: {len(with_ov)} of {len(langs)}")
            fs.append(Finding("composition.mixed_relation_in_role", FAIL if bad else WARNING,
                              f"role {role!r} mixes prompt-target relations across languages: " + "; ".join(parts),
                              "build every row of a role the same way (prompt = start, target = rest of the "
                              "recording); a per-language difference in construction becomes a per-language "
                              "difference in what the model learns", group=role, kind="integrity" if bad
                              else "statistical", value=len(groups)))
    return table, fs


def run(manifest: str, fmap: dict | None = None, policy: str = "backbone", allow: list | None = None,
        audio: bool = True, cfg: dict | None = None) -> tuple:
    """(report, per-row classes) of one manifest (reads the manifest; audio only when ``audio``)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; known: {', '.join(POLICIES)}")
    cfg = dict(CFG, **(cfg or {}))
    pol = dict(POLICIES[policy])
    for k in allow or []:
        if k not in CLASSES:
            raise ValueError(f"--allow {k}: not a relation class ({', '.join(CLASSES)})")
        if k == "unknown":
            raise ValueError("--allow unknown is refused: an undecided relation is never a pass")
        pol[k] = INFO
    rows, fs = parse(manifest, fmap)
    A = Audio(audio)
    by_target = defaultdict(list)
    for r in rows:
        by_target[r["target"]].append(r)
    by_line = {r["line"]: r for r in rows}
    cls = [classify(r, by_target, A, cfg) for r in rows]
    for c in cls:
        lv = pol[c["relation"]]
        if lv not in (PASS, INFO):
            fs.append(Finding(f"relation.{c['relation']}", lv, c["reason"],
                              {"overlapping": "rebuild the row as prompt = start of the recording, target = the rest "
                                              "(non-overlapping), or use an independent recording of the speaker",
                               "different_speaker": "use a prompt of the target's speaker",
                               "unknown": "add the missing interval / speaker fields (or map them with --fields)",
                               "reversed_segments": "take the prompt from before the target"}.get(c["relation"], ""),
                              kind="integrity" if lv in (FAIL, NOT_MEASURED) else "statistical", group=c["lang"],
                              examples=[f"line {c['line']}"]))
        if c.get("declared_conflict"):
            fs.append(Finding("relation.self_prompt_conflict", WARNING, c["declared_conflict"],
                              "fix the self_prompt field or the paths", kind="statistical", group=c["lang"],
                              examples=[f"line {c['line']}"]))
        r = by_line[c["line"]]
        if c["relation"] == "continuation":
            _boundary(c, r, A, cfg, fs)
        if c.get("same_recording") and r["prompt_speaker"] is not None and r["speaker"] is not None \
                and str(r["prompt_speaker"]) != str(r["speaker"]):
            fs.append(Finding("speaker.label_conflict", FAIL, f"same recording but speaker {r['speaker']} vs "
                              f"prompt_speaker {r['prompt_speaker']}", "fix the speaker labels",
                              group=c["lang"], examples=[f"line {c['line']}"]))
    tstats = _transcripts(cls, rows, by_target, A, cfg, fs)
    if A.enabled:
        for p, why in sorted(A.problems.items()):
            fs.append(Finding("integrity.audio_" + ("missing" if why == "missing" else "unreadable"), FAIL,
                              f"audio {why}", "fix the path or the file", examples=[p]))
    table, cfs = composition(cls, pol)
    fs += cfs
    rel = Counter(c["relation"] for c in cls)
    spk = Counter(c.get("speaker_check", "implied (same recording)" if c.get("same_recording") else "n/a")
                  for c in cls)
    not_measured = [] if audio else [
        "content identity of differently named files (sha256)", "target duration from the audio file",
        "cut inside speech at the prompt / target boundary (energy estimate)",
        "duration longer than the recording (transcript heuristic)", "audio presence and readability"]
    if not_measured:
        fs.append(Finding("contract.not_measured_manifest_only", WARNING, "manifest-only mode: "
                          + "; ".join(not_measured) + " NOT MEASURED", "run with audio access to measure them",
                          kind="statistical"))
    fs = merge_findings(fs)
    checks = _checks(fs, rel, audio, cls)
    rep = {"tool": "stit", "version": __version__, "kind": "training_contract", "manifest": manifest,
           "evaluator": {"name": NAME, "version": VERSION}, "policy": policy,
           "policy_levels": {k: pol[k] for k in CLASSES}, "allowed": sorted(allow or []),
           "mode": "audio" if audio else "manifest-only", "config": cfg, "rows": len(cls),
           "relations": {k: rel.get(k, 0) for k in CLASSES},
           "relation_shares": {k: round(rel.get(k, 0) / len(cls), 4) if cls else None for k in CLASSES},
           "speaker_check": dict(sorted(spk.items())), "composition": table, "checks": checks,
           "transcript_heuristics": tstats, "not_measured": not_measured,
           "findings": [f.to_dict() for f in fs], "verdict": overall(fs) if cls else NOT_MEASURED}
    if not cls:
        rep["findings"].append({"check": "contract.no_rows", "level": NOT_MEASURED, "message": "no row classified",
                                "evidence": "MEASURED"})
    return rep, cls


def _checks(fs: list, rel: Counter, audio: bool, cls: list) -> list:
    """One outcome per check family (PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED) (pure)."""
    out = []
    fams = (("relation", "relation.", "prompt-target relation of every row"),
            ("boundary", "boundary.", "continuation boundaries (gap, prompt / target duration, cut: estimate)"),
            ("transcript", "transcript.", "target transcript consistency (heuristics)"),
            ("speaker", "speaker.", "prompt speaker == target speaker"),
            ("composition", "composition.", "relation classes per role and language"),
            ("integrity", "integrity.", "paths and audio"))
    for name, pre, what in fams:
        mine = [f for f in fs if f.check.startswith(pre)]
        lv = overall(mine)
        o = OUTCOME.get(lv, "INCONCLUSIVE")
        note = ""
        if name == "boundary" and not any(c["relation"] == "continuation" for c in cls):
            o, note = "UNSUPPORTED", "no continuation row"
        if name == "speaker":
            unk = sum(c.get("speaker_check") == "NOT_MEASURED" for c in cls)
            if unk and o in ("PASS", "WARN"):
                o, note = "INCONCLUSIVE", f"{unk} rows without both speaker ids"
        if name == "integrity" and not audio and o == "PASS":
            o, note = "UNSUPPORTED", "manifest-only: audio not read"
        out.append({"check": name, "what": what, "outcome": o, "findings": sum(f.value or 1 for f in mine),
                    "note": note})
    if not audio:
        out.append({"check": "audio_measures", "what": "content identity, cut-in-speech estimate, file durations",
                    "outcome": "UNSUPPORTED", "findings": 0, "note": "manifest-only: NOT MEASURED"})
    return out


def write_rows(cls: list, path: str, force: bool = False) -> None:
    """The per-row classes as JSONL (never overwrites an existing file unless ``force``)."""
    p = Path(path)
    if p.exists() and not force:
        raise ValueError(f"{path} exists: refusing to overwrite (pass --force)")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for c in cls:
            d = {k: v for k, v in c.items() if k != "intervals"}
            if c.get("intervals"):
                iv = c["intervals"]
                d["prompt_interval"] = iv["prompt"]
                d["target_interval"] = [iv["target"][0], None if iv["target"][1] is not None and
                                        math.isinf(iv["target"][1]) else iv["target"][1]]
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")


def text_lines(rep: dict, T) -> list:
    out = [f"policy {rep['policy']} ({', '.join(f'{k}={v}' for k, v in rep['policy_levels'].items())}); "
           f"mode {rep['mode']}; {rep['rows']} rows",
           "relations: " + ", ".join(f"{k} {v} ({rep['relation_shares'][k]:.1%})" for k, v in rep["relations"].items()
                                     if v),
           "Per role and language:"]
    short = {"overlapping": "overlap", "continuation": "contin", "independent_same_speaker": "indep_spk",
             "different_speaker": "diff_spk", "reversed_segments": "reversed", "no_prompt": "no_prompt",
             "unknown": "unknown"}
    rows = [{"role": r["role"], "lang": r["lang"], "n": r["n"], **{short[k]: r[k] for k in CLASSES},
             "overlap_share": r["overlapping_share"]} for r in rep["composition"]]
    out += T(rows, ["role", "lang", "n"] + [short[k] for k in CLASSES] + ["overlap_share"])
    out.append("Checks:")
    out += T(rep["checks"], ["check", "outcome", "findings", "note", "what"])
    if rep["not_measured"]:
        out.append("NOT MEASURED (manifest-only): " + "; ".join(rep["not_measured"]))
    out.append("Transcript checks are heuristics (WARNING at most); cut-in-speech is an energy estimate.")
    return out
