"""Audio-to-IPA runner interface and phonetic comparison (``stit.recognition/0``; stdlib only; EXPERIMENTAL).

STIT never runs a recogniser. A runner (any process, any environment; ``examples/runners/phone_recognizer_runner.py``
is one) writes one JSON object per recognised file:

    {"schema": "stit.recognition/0",
     "item": "W_sw_1/iso_base#s11",            # the generation key (stit.genaudio.key), or a recording id
     "system": "candidate-a",                  # the system that produced the audio ("real" for recordings)
     "recogniser": {"name": "wav2vec2-xlsr-53-espeak-cv-ft", "version": "hf-snapshot", "weights_sha256": "...",
                    "decoder": "ctc-greedy"},
     "status": "MEASURED",                     # MEASURED | ABSTAINED | ERROR (with "reason")
     "phones": ["t", "ʃ", "a", "k", "u", "l", "a"],          # what the recogniser emitted, in order
     "times": [[0.10, 0.14], ...] | null,      # seconds per phone when the decoder gives them
     "confidence": [0.93, ...] | null,         # per-phone posterior when the decoder gives it
     "audio_sha256": "..."}                    # optional: the file the transcript belongs to

Rules that keep the evidence honest:
- ``observed_recognition`` (the runner's phones) and ``expected_g2p`` (the IPA the system was TOLD, a frontend
  output) are separate fields everywhere. A disagreement can be a frontend error, a realisation error or a recogniser
  error; nothing here decides which. ASR text passed through G2P is NOT an acoustic measurement and must not be fed
  in as ``phones``.
- A measure computed from a recogniser is believed only where the same recogniser was calibrated on REAL speech of
  that language (``calibrate``: clean false-positive rate on real recordings + a chance-level control); elsewhere a
  gate is UNSUPPORTED / INCONCLUSIVE, never a model failure or success.
- A phone the recogniser's inventory cannot emit (clicks, ɬ for the espeak-vocabulary wav2vec2 model) can never be
  checked with it (``stit.phonetics.representable``).

Content measures (evaluator ``phone_content`` v1, upstream = the recogniser identity), ported from earlier project
scripts:

    content_dist      best-window normalised edit distance of the target (``target_ipa`` or ``ipa``) inside the
                      transcript (numeric); content_missing = content_dist > 0.35
    first_phone_bad   the best window does not start with the target's first phone (by ``condition`` = position)
    extra_material    transcript >= 1.6 x the requested phones for <= 12 requested phones (continuation)
    per / gross_content   phone error rate against the requested IPA (``stit.phonetics``) / per > 0.5
    last_phone_missing  the output stopped before the last requested phone (truncation reading: some optimal
                      alignment deletes it; a substitution counts as reached): the content-end measure of the
                      backbone-adaptation EOS check
    prompt_leak       share of the transcript's phone 3-grams found in the voice prompt's transcript and not in the
                      requested text (needs a recognition record of the prompt, system "prompt");
                      prompt_leak_flag = prompt_leak > 0.2
    *@chance          the same window measures against ANOTHER target of the same language (seeded): the chance
                      level a gate must beat before a content measure means anything for that group
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

from . import observation as obs
from . import phonetics as P
from . import segmentation as SEG

SCHEMA = "stit.recognition/0"
NAME, VERSION = "phone_content", "2"
CFG = {"missing_dist": 0.35, "extra_ratio": 1.6, "extra_max_phones": 12, "gross_per": 0.5, "leak_flag": 0.2,
       "chance": True}


def validate(r: dict) -> list:
    """Schema problems of one recognition record (pure)."""
    p = []
    if r.get("schema") != SCHEMA:
        p.append(f"schema must be {SCHEMA}")
    for k in ("item", "system"):
        if not isinstance(r.get(k), str) or not r.get(k):
            p.append(f"{k} must be a non-empty string")
    rec = r.get("recogniser")
    if not isinstance(rec, dict) or not rec.get("name") or not rec.get("version"):
        p.append("recogniser needs name and version")
    st = r.get("status", "MEASURED")
    if st not in obs.STATUSES:
        p.append(f"status must be one of {obs.STATUSES}")
    if st == "MEASURED" and not isinstance(r.get("phones"), list):
        p.append("a MEASURED record needs a phones list")
    if st != "MEASURED" and not r.get("reason"):
        p.append(f"{st} needs a reason")
    for k in ("times", "confidence"):
        v = r.get(k)
        if v is not None and (not isinstance(v, list) or len(v) != len(r.get("phones") or [])):
            p.append(f"{k} must have one entry per phone")
    return p


def make(item: str, system: str, recogniser: dict, phones=None, times=None, confidence=None, status="MEASURED",
         reason="", audio_sha256=None) -> dict:
    r = {"schema": SCHEMA, "item": item, "system": system, "recogniser": dict(recogniser), "status": status,
         "reason": reason, "phones": list(phones) if phones is not None else None,
         "times": times, "confidence": confidence, "audio_sha256": audio_sha256}
    pr = validate(r)
    if pr:
        raise ValueError("; ".join(pr))
    return r


def load(path: str) -> list:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        pr = validate(r)
        if pr:
            raise ValueError(f"{path}:{n}: " + "; ".join(pr))
        out.append(r)
    return out


def dump(records: list, path: str) -> None:
    Path(path).write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records),
                          encoding="utf-8")


def recogniser_id(rec: dict) -> dict:
    """The upstream identity block of a recogniser (pure)."""
    return {k: rec.get(k) for k in ("name", "version", "weights_sha256", "decoder") if rec.get(k) is not None}


# --------------------------------------------------------------------------------------------- comparison (pure)
# The single segmentation contract (stit.segmentation, stit.ipa-seg/1) with the equivalences a phone recogniser
# comparison declares by default: the recogniser writes affricates without tie bars, never stress or tone letters,
# and ASCII g. Marks the recogniser cannot emit are declared on top (``strip_marks:...``) by the caller.
RECOGNISER_EQ = ("ascii_g", "untie", "ignore_stress", "ignore_tone")


def ref_segments(ipa: str, equivalences=RECOGNISER_EQ) -> list:
    return SEG.segments(ipa or "", equivalences)


def hyp_segments(hyp, equivalences=RECOGNISER_EQ) -> tuple:
    """(segments, index of the recogniser token each came from) (pure). A token list keeps one segment per token (the
    recogniser's own unit); a string is segmented by the contract."""
    if isinstance(hyp, (list, tuple)):
        out, src = [], []
        for k, t in enumerate(hyp):
            a = SEG.apply([unicodedata.normalize("NFC", t)], equivalences)
            if a:
                out.append(a[0])
                src.append(k)
        return out, src
    segs = SEG.segments(hyp or "", equivalences)
    return segs, list(range(len(segs)))


def compare(expected_ipa: str, record: dict, equivalences=RECOGNISER_EQ) -> dict:
    """Expected (G2P) phones vs observed (recognised) phones of one file under the segmentation contract: the
    alignment as operations with positions, times and confidences where the recogniser gave them, and the error
    counts. The two sides stay separate fields; the declared equivalences are recorded."""
    exp = ref_segments(expected_ipa, equivalences)
    seen, src = hyp_segments(record.get("phones") or [], equivalences)
    times, conf = record.get("times"), record.get("confidence")
    ops, i, j = [], 0, 0
    pairs = P.align(exp, seen)
    for e, o in pairs:
        op = {"op": "equal" if e == o else "sub" if e is not None and o is not None else "del" if o is None
              else "ins", "expected_g2p": e, "observed_recognition": o,
              "expected_index": i if e is not None else None, "observed_index": j if o is not None else None}
        if o is not None:
            k = src[j]
            if times is not None:
                op["time"] = times[k]
            if conf is not None:
                op["confidence"] = conf[k]
        ops.append(op)
        i += e is not None
        j += o is not None
    return {"expected_g2p": exp, "observed_recognition": seen, "ops": ops, "counts": P.error_rates(pairs),
            "recogniser": recogniser_id(record.get("recogniser") or {}), **SEG.contract_header(equivalences),
            "note": "expected_g2p is what the system was told (a frontend output), not ground truth"}


def window(hyp, target, equivalences=RECOGNISER_EQ) -> tuple:
    """(edit distance of the best-matching window of ``hyp`` for ``target`` over contract segments, divided by the
    target's length; the window starts with the target's first segment) (pure). (1.0, False) when either is empty."""
    h = hyp_segments(hyp, equivalences)[0] if isinstance(hyp, (list, tuple)) else SEG.segments(hyp or "",
                                                                                                equivalences)
    t = SEG.segments(target or "", equivalences)
    n, m = len(h), len(t)
    if not m or not n:
        return 1.0, False
    prev, start = [0] * (n + 1), list(range(n + 1))
    for i in range(1, m + 1):
        cur, st = [i] + [0] * n, [0] + [0] * n
        for j in range(1, n + 1):
            c = [(prev[j - 1] + (h[j - 1] != t[i - 1]), start[j - 1]), (prev[j] + 1, start[j]),
                 (cur[j - 1] + 1, st[j - 1])]
            cur[j], st[j] = min(c)
        prev, start = cur, st
    j = min(range(n + 1), key=lambda k: prev[k])
    s0 = start[j]
    return round(prev[j] / m, 3), bool(s0 < n and h[s0] == t[0])


def _grams(seq: list, n: int = 3) -> set:
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def leak(hyp, ref_ipa: str, prompt_hyp, equivalences=RECOGNISER_EQ) -> float:
    """Share of the transcript's segment 3-grams that occur in the prompt's transcript and not in the requested text
    (pure; contract segments)."""
    def seg(x):
        return hyp_segments(x, equivalences)[0] if isinstance(x, (list, tuple)) else SEG.segments(x or "",
                                                                                                    equivalences)
    h, p, r = seg(hyp), seg(prompt_hyp), SEG.segments(ref_ipa or "", equivalences)
    gh = [tuple(h[i:i + 3]) for i in range(len(h) - 2)]
    gp, gr = _grams(p), _grams(r)
    return round(sum(1 for g in gh if g in gp and g not in gr) / max(1, len(gh)), 3)


def _other_target(row: dict, pool: dict) -> str | None:
    """A different target of the same language, chosen by a stable hash of the key (pure, deterministic)."""
    own = row.get("target_ipa") or row.get("ipa")
    cands = sorted(t for t in pool.get(row.get("lang"), ()) if t != own)
    if not cands:
        return None
    return cands[int(hashlib.sha256(row["key"].encode()).hexdigest(), 16) % len(cands)]


def evaluator(recogniser: dict, cfg: dict | None = None) -> dict:
    c = dict(CFG, **(cfg or {}))
    return {"name": NAME, "version": VERSION, "weights_sha256": None,
            "config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
            "upstream": [recogniser_id(recogniser)]}


def _dist(a: list, b: list) -> int:
    c = P.error_rates(P.align(a, b))
    return c["sub"] + c["del"] + c["ins"]


def last_phone_missing(expected: list, observed: list) -> bool | None:
    """True when the output stopped before the last expected phone, read as a truncation (pure): some optimal
    alignment deletes that phone, i.e. dropping it from the reference lowers the edit distance by exactly one. A
    substitution in last position counts as reached. None without an expected phone."""
    if not expected:
        return None
    return _dist(expected[:-1], observed) == _dist(expected, observed) - 1


def observe(rows: list, records: list, cfg: dict | None = None, equiv: dict | None = None) -> list:
    """Content observations of generation rows (``stit.genaudio.load`` rows) from recognition records (pure).

    A row without a record gets no observation (the suite counts it missing); an ABSTAINED / ERROR record gives the
    same status on every measure. Prompt records are matched by ``system == "prompt"`` and ``item`` = the row's
    ``voice_prompt`` as written in the manifest."""
    c = dict(CFG, **(cfg or {}))
    rec = {(r["system"], r["item"]): r for r in records}
    pool: dict = {}
    for r in rows:
        t = r.get("target_ipa") or r.get("ipa")
        if t:
            pool.setdefault(r.get("lang"), set()).add(t)
    out = []
    for r in rows:
        x = rec.get((r["system"], r["key"]))
        if x is None:
            continue
        ev = evaluator(x["recogniser"], cfg)
        sc = dict(lang=r.get("lang"), condition=r.get("condition"), cluster=str(r["item"]))
        target, ipa = r.get("target_ipa") or r.get("ipa"), r.get("ipa")
        names = ["content_dist", "content_missing", "first_phone_bad", "extra_material", "per", "gross_content",
                 "last_phone_missing"]
        if x.get("status", "MEASURED") != "MEASURED" or not target:
            why = x.get("reason") or "no requested IPA"
            st = x.get("status") if x.get("status", "MEASURED") != "MEASURED" else obs.ABSTAINED
            out += [obs.make(r["key"], r["system"], ev, q, None, st, why, None, **sc) for q in names]
            continue
        hyp = x.get("phones") or []
        d, first = window(hyp, target)
        n_req = len(SEG.segments(ipa or target, RECOGNISER_EQ))
        n_hyp = len(hyp_segments(hyp)[0])
        cmp_ = compare(ipa or target, x)
        per = cmp_["counts"]["per"]
        last = last_phone_missing(cmp_["expected_g2p"], cmp_["observed_recognition"])
        vals = {"content_dist": d, "content_missing": d > c["missing_dist"], "first_phone_bad": not first,
                "extra_material": bool(n_hyp and n_hyp >= c["extra_ratio"] * n_req and n_req <= c["extra_max_phones"]),
                "per": per, "gross_content": None if per is None else per > c["gross_per"],
                "last_phone_missing": last}
        for q in names:
            v = vals[q]
            out.append(obs.make(r["key"], r["system"], ev, q, v, obs.MEASURED if v is not None else obs.ABSTAINED,
                                "" if v is not None else "empty reference", None, **sc))
        if c["chance"]:
            other = _other_target(r, pool)
            if other is None:
                for q in ("content_missing@chance", "first_phone_bad@chance"):
                    out.append(obs.make(r["key"], r["system"], ev, q, None, obs.ABSTAINED,
                                        "no other target of this language", None, **sc))
            else:
                dc, fc = window(hyp, other)
                out.append(obs.make(r["key"], r["system"], ev, "content_missing@chance", dc > c["missing_dist"],
                                    **sc))
                out.append(obs.make(r["key"], r["system"], ev, "first_phone_bad@chance", not fc, **sc))
        if r.get("voice_prompt"):
            pr = rec.get(("prompt", r["voice_prompt"]))
            if pr is None or pr.get("status", "MEASURED") != "MEASURED":
                out.append(obs.make(r["key"], r["system"], ev, "prompt_leak", None, obs.ABSTAINED,
                                    "no recognition of the voice prompt", None, **sc))
                out.append(obs.make(r["key"], r["system"], ev, "prompt_leak_flag", None, obs.ABSTAINED,
                                    "no recognition of the voice prompt", None, **sc))
            else:
                lk = leak(hyp, ipa or target, pr.get("phones") or [])
                out.append(obs.make(r["key"], r["system"], ev, "prompt_leak", lk, **sc))
                out.append(obs.make(r["key"], r["system"], ev, "prompt_leak_flag", lk > c["leak_flag"], **sc))
    return out


# --------------------------------------------------------------------------------------------- inventory limits (pure)
def unemittable(inventory, phones) -> list:
    """The phones a recogniser can never emit: neither the phone (NFC, tie bar removed) nor its base letter is in any
    output token (pure). ``inventory``: the recogniser's tokens. Every gate about such a phone is UNSUPPORTED for this
    recogniser by construction: its silence about the phone is not evidence about the audio."""
    toks = [P.canon(t) for t in inventory]
    out = []
    for p in phones:
        c = P.canon(p)
        base = c[:1]
        if not any(c in t or base in t for t in toks):
            out.append(p)
    return out


def unsupported_cells(evaluator: dict, measure: str, lang: str, inventory, phones, source: str = "",
                      date: str = "") -> dict:
    """Rejected calibration cells (feature = the phone) for every phone the recogniser cannot emit (pure): a failed
    ``representable`` test, so a lookup gives UNSUPPORTED, never a pass."""
    from . import calibration
    cells = []
    for p in unemittable(inventory, phones):
        c = calibration.cell(evaluator, measure, {"representable": {"phone": p, "pass": False,
                                                                    "reason": "not in the recogniser's output "
                                                                              "inventory"}},
                             lang=lang, feature=p, source=source, date=date)
        cells.append(c)
    return calibration.registry(cells)


def emission_cells(evaluator: dict, lang: str, rows: list, phones, min_tokens: int = 20, min_recall: float = 0.5,
                   source: str = "", date: str = "") -> dict:
    """Per phone: how often the recogniser emits it where REAL speech expects it (pure). ``rows``: [{"ref"
    (expected IPA), "hyp" (recognised phones list or string)}] of real recordings. A phone with ``min_tokens``
    expected tokens and recall < ``min_recall`` gets a failed ``real_speech`` test (rejected -> UNSUPPORTED); fewer
    tokens -> not_tested. Recall = aligned positions where the recogniser emitted the phone (base letter match)."""
    from . import calibration
    want = {P.canon(p) for p in phones}
    cnt = {p: [0, 0] for p in want}
    emitted_anywhere = {p: 0 for p in want}
    for r in rows:
        ref = SEG.segments(r["ref"], RECOGNISER_EQ)
        hyp = hyp_segments(list(r["hyp"]) if isinstance(r["hyp"], (list, tuple)) else r["hyp"])[0]
        for h in hyp:
            for p in want:
                if p in h:
                    emitted_anywhere[p] += 1
        for e, o in P.align(ref, hyp):
            if e is None:
                continue
            for p in want:
                if p in e:
                    cnt[p][0] += 1
                    cnt[p][1] += int(o is not None and p in o)
    cells = []
    for p in sorted(want):
        n, k = cnt[p]
        tests = {}
        if n >= min_tokens:
            tests["real_speech"] = {"expected_tokens": n, "emitted_at_position": k, "recall": round(k / n, 4),
                                    "emitted_anywhere": emitted_anywhere[p], "min_recall": min_recall,
                                    "pass": k / n >= min_recall}
        c = calibration.cell(evaluator, "phone_emitted", tests, lang=lang, feature=p, source=source, date=date)
        if not tests:
            c["reason"] = f"{n} expected tokens on real speech (< {min_tokens})"
        cells.append(c)
    return calibration.registry(cells)


# --------------------------------------------------------------------------------------------- calibration (pure)
def calibrate(real_rows: list, records: list, max_fp: float = 0.1, min_chance_gap: float = 0.3, min_n: int = 20,
              cfg: dict | None = None, source: str = "", date: str = "") -> dict:
    """``stit.calibration/0`` cells for the content measures of one recogniser, per language, from REAL recordings
    (rows in the generation format with system "real", their recognition records under the same key).

    Tests per (language, measure): ``clean_fp`` = share of real recordings flagged (<= ``max_fp``), and ``chance`` =
    the flag rate against another word of the language minus the real rate (>= ``min_chance_gap``: the measure
    separates the right target from a wrong one). Fewer than ``min_n`` real recordings -> no test (not_tested)."""
    from . import calibration
    o = observe(real_rows, records, cfg)
    if not o:
        return calibration.registry([])
    ev = o[0]["evaluator"]
    by: dict = {}
    for x in o:
        if x["status"] != obs.MEASURED or not isinstance(x["value"], bool):
            continue
        by.setdefault((x["scope"]["lang"], x["measure"]), []).append(x["value"])
    cells = []
    for lang in sorted({k[0] for k in by}, key=str):
        for m in ("content_missing", "first_phone_bad", "extra_material", "gross_content", "last_phone_missing"):
            v = by.get((lang, m), [])
            ch = by.get((lang, f"{m}@chance"))
            tests = {}
            if len(v) >= min_n:
                fp = sum(v) / len(v)
                tests["clean_fp"] = {"n": len(v), "rate": round(fp, 4), "max": max_fp, "pass": fp <= max_fp,
                                     "data": "real recordings of the requested text"}
                if ch is not None and len(ch) >= min_n:
                    cr = sum(ch) / len(ch)
                    tests["chance"] = {"n": len(ch), "chance_rate": round(cr, 4), "real_rate": round(fp, 4),
                                       "gap": round(cr - fp, 4), "min_gap": min_chance_gap,
                                       "pass": cr - fp >= min_chance_gap}
            c = calibration.cell(ev, m, tests, lang=lang, source=source, date=date)
            if not tests:
                c["reason"] = f"{len(v)} real recordings (< {min_n})"
            cells.append(c)
    return calibration.registry(cells)


def calibrate_leak(negative: list, positive: list, records: list, max_fp: float = 0.05, min_rate: float = 0.8,
                   min_n: int = 10, cfg: dict | None = None, source: str = "", date: str = "") -> dict:
    """``prompt_leak_flag`` cells per language from controls on REAL speech (pure). ``negative``: real recordings of
    the requested text with an unrelated voice prompt (no echo: the flag must stay quiet, ``clean_fp`` <=
    ``max_fp``); ``positive``: the same recordings with that prompt planted before them (``stit.faults.prepend_echo``:
    the flag must fire, ``sensitivity`` >= ``min_rate``). Rows in the generation format with ``voice_prompt``;
    prompt transcripts are records with system "prompt"."""
    from . import calibration
    o = [x for x in observe(negative + positive, records, cfg) if x["measure"] == "prompt_leak_flag"]
    sysn = {r["system"] for r in negative}
    by: dict = {}
    for x in o:
        if x["status"] == obs.MEASURED:
            by.setdefault((x["scope"]["lang"], x["system"] in sysn), []).append(x["value"])
    ev = o[0]["evaluator"] if o else None
    cells = []
    for lang in sorted({k[0] for k in by}, key=str):
        neg, pos = by.get((lang, True), []), by.get((lang, False), [])
        tests = {}
        if len(neg) >= min_n and len(pos) >= min_n:
            fp, rate = sum(neg) / len(neg), sum(pos) / len(pos)
            tests = {"clean_fp": {"n": len(neg), "rate": round(fp, 4), "max": max_fp, "pass": fp <= max_fp,
                                  "data": "real recordings, unrelated prompt"},
                     "sensitivity": {"fault": "prepend_echo", "n": len(pos), "rate": round(rate, 4), "min": min_rate,
                                     "pass": rate >= min_rate}}
        c = calibration.cell(ev, "prompt_leak_flag", tests, lang=lang, source=source, date=date)
        if not tests:
            c["reason"] = f"{len(neg)} negative / {len(pos)} positive controls (< {min_n})"
        cells.append(c)
    return calibration.registry(cells)
