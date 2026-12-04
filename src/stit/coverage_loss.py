"""Coverage lost by cleaning a training manifest (``stit coverage-loss``; stdlib, soundfile only for durations;
EXPERIMENTAL).

A clean-up that drops, cuts or re-splits rows (for example splitting every recording into a voice prompt and a
target) can remove much more of a low-resource language than of the corpus as a whole, and can make rare segments
and contrasts disappear. This audit compares the manifest BEFORE and AFTER the clean-up, per language, on what the
rows declare (label counts, never acoustics):

    rows              every manifest row (a weighted manifest repeats rows on purpose)
    unique_rows       distinct (path, start) rows
    unique_hours      seconds of the distinct rows' target audio (``duration`` of the row, or the audio file's
                      length with audio access); never weighted, prompts not counted
    speakers          distinct values of the speaker field
    phones            the phone inventory under the segmentation contract (``stit.ipa-seg/1``), tokens per phone
                      counted on the distinct rows (``stit.atlas``)
    contrasts         marked / unmarked pairs (default: every labelled phone with marks whose plain base is also in
                      the language's inventory BEFORE, e.g. tˤ|t, kʰ|k, aː|a; plus ``--pair MARKED|UNMARKED``):
                      tokens of each member before / after

Findings (thresholds in ``CFG``, engineering defaults, configurable with ``--config``; not calibrated harm
thresholds):

    coverage.language_lost     a language with rows before and none after                         FAIL
    coverage.hours             unique hours lost > ``hours_fail`` (0.50) FAIL, > ``hours_warn`` (0.20) WARNING
    coverage.speakers          speakers lost, same rule with ``speakers_fail`` / ``speakers_warn``
    coverage.phone_lost        a phone of the language disappears (>= ``min_tokens_before`` tokens before) FAIL
    coverage.vocabulary_lost   a segment present anywhere before is absent everywhere after (a vocabulary built
                               from the cleaned corpus loses it)                                FAIL
    coverage.contrast_lost     a member of a contrast pair disappears                            FAIL
    coverage.contrast_thin     a member falls below ``contrast_floor`` tokens (it had at least that many)  WARNING
    coverage.phone_thinned     a phone with >= ``contrast_floor`` tokens loses > ``phone_drop_warn`` of them WARNING
    coverage.hours_not_measured  a language whose rows give no duration and no audio was read      NOT_MEASURED

That a coverage loss made a retrained model worse is a hypothesis per case, never implied by this audit: it flags
what the clean-up removed, before any GPU time is spent training on it.
"""
from __future__ import annotations

import collections
import unicodedata
from pathlib import Path

from . import __version__
from . import atlas as AT
from .segmentation import marks
from .verdict import FAIL, INFO, NOT_MEASURED, PASS, WARNING, Finding, overall

NAME, VERSION = "coverage_loss", "1"
CFG = {"hours_warn": 0.20, "hours_fail": 0.50, "speakers_warn": 0.20, "speakers_fail": 0.50, "phone_drop_warn": 0.50,
       "contrast_floor": 20, "min_tokens_before": 1, "phone_lost_level": FAIL, "contrast_lost_level": FAIL,
       "vocabulary_lost_level": FAIL}
LEVELS = (FAIL, WARNING, INFO)


def plain(phone: str) -> str:
    """The phone without its marks (combining characters and modifier letters), NFC (pure)."""
    d = unicodedata.normalize("NFD", phone)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in marks(phone)))


def default_pairs(inventory) -> list:
    """(marked, unmarked) pairs of an inventory: every phone with marks whose plain base is also in it (pure)."""
    inv = set(inventory)
    return sorted({(p, plain(p)) for p in inv if marks(p) and plain(p) and plain(p) != p and plain(p) in inv})


def _durations(rows: list, manifest: str, audio: bool) -> None:
    """Fill ``seconds`` from the audio file for rows without a duration (reads file headers), in place."""
    if not audio:
        return
    import soundfile as sf
    base = Path(manifest).resolve().parent
    for r in rows:
        if r["has_duration"]:
            continue
        p = Path(r["key"]) if Path(r["key"]).is_absolute() else base / r["key"]
        try:
            info = sf.info(str(p))
            r["seconds"], r["has_duration"] = info.frames / info.samplerate, True
        except (RuntimeError, OSError):
            r["duration_problem"] = "unreadable" if p.exists() else "missing"


def side(manifest: str, rule=None, speaker_field: str = "speaker", audio: bool = False) -> dict:
    """Per-language counts of one manifest (reads the manifest; audio headers only with ``audio``)."""
    rows = list(AT.stream(manifest, rule, speaker_field=speaker_field))
    _durations(rows, manifest, audio)
    seen, uniq = set(), []
    for r in rows:
        k = (r["key"], r["start"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    at = AT.build(uniq, lang_min=1, thin=0)
    langs = collections.defaultdict(lambda: {"rows": 0, "unique_rows": 0, "seconds": 0.0, "no_duration": 0,
                                             "speakers": set(), "speaker_rows": 0})
    for r in rows:
        langs[r["lang"]]["rows"] += 1
    for r in uniq:
        L = langs[r["lang"]]
        L["unique_rows"] += 1
        if r["has_duration"]:
            L["seconds"] += r["seconds"]
        else:
            L["no_duration"] += 1
        if r.get("speaker") not in (None, ""):
            L["speakers"].add(str(r["speaker"]))
            L["speaker_rows"] += 1
    phones = collections.defaultdict(dict)
    for p, v in at["phones"].items():
        for lg, n in v["langs"].items():
            phones[lg][p] = n
    return {"manifest": manifest, "languages": {lg: {**v, "speakers": sorted(v["speakers"])} for lg, v in
                                                langs.items()},
            "phones": {lg: dict(sorted(v.items())) for lg, v in phones.items()}, "vocabulary": sorted(at["phones"])}


def _share(b, a):
    return None if not b else round((b - a) / b, 4)


def _level(loss, warn, fail):
    if loss is None:
        return None
    if fail is not None and loss > fail:
        return FAIL
    if warn is not None and loss > warn:
        return WARNING
    return PASS


def compare(before: dict, after: dict, pairs=None, use_default_pairs: bool = True, cfg: dict | None = None) -> dict:
    """The audit report from two ``side`` results (pure)."""
    c = dict(CFG, **(cfg or {}))
    for k in ("phone_lost_level", "contrast_lost_level", "vocabulary_lost_level"):
        if c[k] not in LEVELS:
            raise ValueError(f"{k} must be one of {LEVELS}")
    fs, table, ctab = [], [], []
    lost_vocab = sorted(set(before["vocabulary"]) - set(after["vocabulary"]))
    if lost_vocab:
        fs.append(Finding("coverage.vocabulary_lost", c["vocabulary_lost_level"],
                          f"{len(lost_vocab)} segments present before are absent from the whole cleaned manifest: "
                          + " ".join(lost_vocab[:30]), "keep rows that carry them, or record the loss as a decision "
                          "(a vocabulary or token inventory built from the cleaned corpus will not contain them)",
                          kind="integrity", value=len(lost_vocab), examples=lost_vocab[:10]))
    for lg in sorted(set(before["languages"]) | set(after["languages"]), key=str):
        B = before["languages"].get(lg) or {"rows": 0, "unique_rows": 0, "seconds": 0.0, "no_duration": 0,
                                            "speakers": [], "speaker_rows": 0}
        A = after["languages"].get(lg) or {"rows": 0, "unique_rows": 0, "seconds": 0.0, "no_duration": 0,
                                           "speakers": [], "speaker_rows": 0}
        pb, pa = before["phones"].get(lg, {}), after["phones"].get(lg, {})
        mine = []
        if B["rows"] and not A["rows"]:
            mine.append(Finding("coverage.language_lost", FAIL, f"{lg}: {B['rows']} rows before, none after",
                                "keep the language or record its removal as a decision", group=lg, value=B["rows"]))
        hours_ok = not B["no_duration"] and not A["no_duration"]
        hloss = _share(B["seconds"], A["seconds"]) if hours_ok else None
        if not hours_ok and B["rows"]:
            mine.append(Finding("coverage.hours_not_measured", NOT_MEASURED,
                                f"{lg}: {B['no_duration']} rows before / {A['no_duration']} after without a duration "
                                "(and no audio read): unique hours NOT MEASURED", "add durations to the rows or run "
                                "with audio access (without --manifest-only)", group=lg))
        hl = _level(hloss, c["hours_warn"], c["hours_fail"])
        if hl in (WARNING, FAIL):
            mine.append(Finding("coverage.hours", hl, f"{lg}: unique hours {B['seconds'] / 3600:.2f} -> "
                                f"{A['seconds'] / 3600:.2f} ({hloss:.0%} lost)", "check what the clean-up dropped in "
                                "this language (e.g. rows too short to split); keep the hours before training on it",
                                kind="integrity" if hl == FAIL else "statistical", group=lg, value=hloss,
                                threshold=c["hours_fail"] if hl == FAIL else c["hours_warn"]))
        sb, sa = len(B["speakers"]), len(A["speakers"])
        sloss = _share(sb, sa) if B["speaker_rows"] else None
        sl = _level(sloss, c["speakers_warn"], c["speakers_fail"])
        if sl in (WARNING, FAIL):
            mine.append(Finding("coverage.speakers", sl, f"{lg}: speakers {sb} -> {sa} ({sloss:.0%} lost)",
                                "keep at least one row per speaker", kind="integrity" if sl == FAIL else
                                "statistical", group=lg, value=sloss))
        lost = sorted(p for p, n in pb.items() if n >= c["min_tokens_before"] and not pa.get(p))
        if lost and A["rows"]:
            mine.append(Finding("coverage.phone_lost", c["phone_lost_level"],
                                f"{lg}: {len(lost)} phones disappear: " + " ".join(
                                    f"{p}({pb[p]})" for p in lost[:20]), "keep rows that carry them",
                                kind="integrity" if c["phone_lost_level"] == FAIL else "statistical", group=lg,
                                value=len(lost), examples=lost[:10]))
        thin = sorted(p for p, n in pb.items() if n >= c["contrast_floor"] and pa.get(p)
                      and (n - pa[p]) / n > c["phone_drop_warn"])
        if thin:
            mine.append(Finding("coverage.phone_thinned", WARNING, f"{lg}: {len(thin)} phones lose more than "
                                f"{c['phone_drop_warn']:.0%} of their tokens: " + " ".join(
                                    f"{p}({pb[p]}->{pa[p]})" for p in thin[:20]), "read before training",
                                kind="statistical", group=lg, value=len(thin), examples=thin[:10]))
        prs = set(default_pairs(pb)) if use_default_pairs else set()
        prs |= {(m, u) for m, u in (pairs or []) if m in pb and u in pb}
        for m, u in sorted(prs):
            row = {"lang": lg, "pair": f"{m}|{u}", "marked_before": pb.get(m, 0), "marked_after": pa.get(m, 0),
                   "unmarked_before": pb.get(u, 0), "unmarked_after": pa.get(u, 0), "status": "kept"}
            gone = [x for x in (m, u) if pb.get(x) and not pa.get(x)]
            thin_m = [x for x in (m, u) if pb.get(x, 0) >= c["contrast_floor"] and 0 < pa.get(x, 0) < c[
                "contrast_floor"]]
            if gone and A["rows"]:
                row["status"] = "lost"
                mine.append(Finding("coverage.contrast_lost", c["contrast_lost_level"],
                                    f"{lg}: contrast {m}|{u} loses {' and '.join(gone)} "
                                    f"({m} {pb.get(m, 0)}->{pa.get(m, 0)}, {u} {pb.get(u, 0)}->{pa.get(u, 0)})",
                                    "keep rows of both members", kind="integrity" if c["contrast_lost_level"] == FAIL
                                    else "statistical", group=lg, examples=[f"{m}|{u}"]))
            elif thin_m:
                row["status"] = "below_floor"
                mine.append(Finding("coverage.contrast_thin", WARNING,
                                    f"{lg}: contrast {m}|{u}: {' and '.join(thin_m)} below {c['contrast_floor']} "
                                    f"tokens ({m} {pb.get(m, 0)}->{pa.get(m, 0)}, {u} {pb.get(u, 0)}->{pa.get(u, 0)})",
                                    "keep rows of both members", kind="statistical", group=lg,
                                    examples=[f"{m}|{u}"]))
            ctab.append(row)
        fs += mine
        table.append({"lang": lg, "rows_before": B["rows"], "rows_after": A["rows"],
                      "unique_rows_before": B["unique_rows"], "unique_rows_after": A["unique_rows"],
                      "hours_before": round(B["seconds"] / 3600, 3) if hours_ok else None,
                      "hours_after": round(A["seconds"] / 3600, 3) if hours_ok else None, "hours_lost": hloss,
                      "speakers_before": sb if B["speaker_rows"] else None,
                      "speakers_after": sa if A["speaker_rows"] else None, "speakers_lost": sloss,
                      "phones_before": len(pb), "phones_after": len(pa), "phones_lost": lost,
                      "tokens_before": sum(pb.values()), "tokens_after": sum(pa.values()),
                      "verdict": overall(mine)})
    tb = sum(v["seconds"] for v in before["languages"].values())
    ta = sum(v["seconds"] for v in after["languages"].values())
    measured = all(r["hours_lost"] is not None for r in table if r["rows_before"])
    totals = {"rows_before": sum(r["rows_before"] for r in table), "rows_after": sum(r["rows_after"] for r in table),
              "hours_before": round(tb / 3600, 3) if measured else None,
              "hours_after": round(ta / 3600, 3) if measured else None,
              "hours_lost": _share(tb, ta) if measured else None}
    if not any(f.level != INFO for f in fs):
        fs.append(Finding("coverage.kept", PASS, "no language, hour share, speaker share, phone or contrast beyond "
                          "the thresholds was lost", kind="info"))
    return {"tool": "stit", "version": __version__, "kind": "coverage_loss",
            "evaluator": {"name": NAME, "version": VERSION}, "before": before["manifest"], "after": after["manifest"],
            "config": c, "segmentation": "stit.ipa-seg/1", "default_pairs": use_default_pairs,
            "pairs": sorted(f"{m}|{u}" for m, u in (pairs or [])), "totals": totals, "languages": table,
            "contrasts": ctab, "vocabulary_lost": lost_vocab,
            "note": "label counts and declared durations of the rows, not acoustics; a loss is a reason to look, "
                    "the harm to a retrained model is a hypothesis",
            "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}


def run(before: str, after: str, rule=None, speaker_field: str = "speaker", audio: bool = False, pairs=None,
        use_default_pairs: bool = True, cfg: dict | None = None) -> dict:
    """The audit of two manifests (reads them; audio headers only with ``audio``)."""
    rep = compare(side(before, rule, speaker_field, audio), side(after, rule, speaker_field, audio), pairs,
                  use_default_pairs, cfg)
    rep["mode"] = "audio durations where rows give none" if audio else "manifest-only (durations from the rows)"
    return rep


def parse_pairs(items) -> list:
    """``MARKED|UNMARKED`` strings (repeatable, or comma lists) -> [(marked, unmarked)] (pure)."""
    out = []
    for it in items or []:
        for x in str(it).split(","):
            m, _, u = x.strip().partition("|")
            if not m or not u:
                raise ValueError(f"--pair {x!r}: expected MARKED|UNMARKED")
            out.append((unicodedata.normalize("NFC", m), unicodedata.normalize("NFC", u)))
    return out


def text_lines(rep: dict, T) -> list:
    t = rep["totals"]
    out = [f"{rep['before']} -> {rep['after']} ({rep.get('mode', '')}); label counts, not acoustics",
           f"total rows {t['rows_before']} -> {t['rows_after']}; unique hours {t['hours_before']} -> "
           f"{t['hours_after']} (lost {t['hours_lost']})"]
    out += T([{"lang": r["lang"], "rows": f"{r['rows_before']}->{r['rows_after']}",
               "uniq_h": f"{r['hours_before']}->{r['hours_after']}", "h_lost": r["hours_lost"],
               "spk": f"{r['speakers_before']}->{r['speakers_after']}",
               "phones": f"{r['phones_before']}->{r['phones_after']}",
               "lost": " ".join(r["phones_lost"][:8]), "verdict": r["verdict"]} for r in rep["languages"]],
             ["lang", "rows", "uniq_h", "h_lost", "spk", "phones", "lost", "verdict"])
    bad = [c for c in rep["contrasts"] if c["status"] != "kept"]
    if bad:
        out += T(bad, ["lang", "pair", "marked_before", "marked_after", "unmarked_before", "unmarked_after", "status"])
    if rep["vocabulary_lost"]:
        out.append("segments leaving the vocabulary: " + " ".join(rep["vocabulary_lost"]))
    return out
