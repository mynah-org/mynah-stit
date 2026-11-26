"""Character coverage of a Hugging Face ``tokenizer.json`` over the transcripts (stdlib only, no ``tokenizers``).

A character the vocabulary does not hold as a piece of its own (alone, or as the word-initial "▁" / "Ġ" form) is
read through byte fallback (several byte tokens per character, a measured 22–36 % token cost in the source project)
or, without byte fallback, becomes the unknown token, which erases the phone. Checked per language:

- ``tokenizer.byte_fallback_chars``  characters only reachable through byte fallback: WARNING, HOLD when they occur
  in more than ``HOLD_UTT_SHARE`` of a language's utterances;
- ``tokenizer.unknown_chars``        characters with neither a piece nor byte fallback: FAIL.

Byte-level BPE tokenizers (GPT-2 style ``ByteLevel`` pre-tokenizer) cover every character through byte merges, so
membership says nothing there: the check reports NOT_MEASURED instead of guessing. Only single characters are
checked, not how a multi-character phone (``t͡ʃ``) is split into pieces. A character that exists only inside longer
pieces counts as uncovered: it may still be read inside those pieces, but wherever they do not match it falls back.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .verdict import FAIL, HOLD, NOT_MEASURED, WARNING, Finding

HOLD_UTT_SHARE = 0.01
PREFIXES = ("", "▁", "Ġ", "##")


def load(path: str) -> dict:
    """{"type", "byte_fallback", "byte_level", "pieces"} of a tokenizer.json (reads the file)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    m = d.get("model") or {}
    v = m.get("vocab") or {}
    pieces = set(v) if isinstance(v, dict) else {x[0] for x in v if isinstance(x, (list, tuple)) and x}
    pieces |= {t.get("content") for t in d.get("added_tokens") or [] if t.get("content")}

    def has_bytelevel(node) -> bool:
        if isinstance(node, dict):
            return node.get("type") == "ByteLevel" or any(has_bytelevel(x) for x in node.values())
        if isinstance(node, list):
            return any(has_bytelevel(x) for x in node)
        return False

    return {"type": m.get("type"), "byte_fallback": bool(m.get("byte_fallback")),
            "byte_level": has_bytelevel(d.get("pre_tokenizer")), "pieces": pieces}


def covered(ch: str, pieces: set) -> bool:
    return any(p + ch in pieces for p in PREFIXES)


def check(rows, tok: dict, hold_share: float = HOLD_UTT_SHARE) -> tuple:
    """(per-language summary, findings) for (lang, key, transcript) rows; one count per unique utterance (pure)."""
    if tok["byte_level"]:
        return {"byte_level": True}, [Finding(
            "tokenizer.byte_level", NOT_MEASURED, "byte-level BPE tokenizer: every character is covered by byte "
            "merges, so character coverage is not measurable this way",
            "measure pieces per phone with the real tokenizer in the training project", kind="statistical")]
    seen, utts = set(), Counter()
    miss_utts: dict = defaultdict(Counter)
    for lang, key, text in rows:
        if (lang, key) in seen:
            continue
        seen.add((lang, key))
        utts[lang] += 1
        for ch in {c for c in text if not c.isspace()}:
            if not covered(ch, tok["pieces"]):
                miss_utts[lang][ch] += 1
    summ, fs = {}, []
    for lang in sorted(utts):
        m = miss_utts.get(lang, Counter())
        affected = m.most_common()
        summ[lang] = {"utts": utts[lang], "uncovered_chars": {c: k for c, k in affected}}
        if not affected:
            continue
        worst = affected[0][1] / utts[lang]
        chars = "".join(c for c, _ in affected[:12])
        if tok["byte_fallback"]:
            lv = HOLD if worst > hold_share else WARNING
            fs.append(Finding("tokenizer.byte_fallback_chars", lv,
                              f"{lang}: {len(affected)} characters only reachable through byte fallback: {chars} "
                              f"(the most frequent in {worst:.1%} of utterances)",
                              "add them to the vocabulary (or map them in the frontend) so each phone is one piece; "
                              "byte fallback multiplies tokens and splits the phone", kind="statistical", group=lang,
                              value=round(worst, 4), threshold=hold_share))
        else:
            fs.append(Finding("tokenizer.unknown_chars", FAIL,
                              f"{lang}: {len(affected)} characters have no piece and no byte fallback: {chars} "
                              f"(the most frequent in {worst:.1%} of utterances)",
                              "they become the unknown token and the phone is erased: extend the vocabulary or fix "
                              "the frontend", group=lang, value=len(affected)))
    return summ, fs
