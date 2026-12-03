"""Segmenter contract check: does a phone segmenter keep apart the phones the labels distinguish? (stdlib only)

Any tool that scores phones goes through a segmenter (IPA string -> list of phones). A segmenter that drops a
contrastive modifier (pharyngealisation ``tˤ`` -> ``t``, aspiration, ejective mark, length, nasalisation, tone ...)
silently scores a marked phone as its plain twin, and every measure built on it inherits the merge.

``check(segment, inventory)`` runs the segmenter on every labelled phone of an inventory ({phone: tokens}, e.g.
``stit atlas`` phones or a manifest's label phones) and FAILS when two distinct labelled phones come out as the same
segment sequence. For each collapse it reports the phones, their token counts and the marks that were lost (the
combining / modifier characters of the longer phone missing from the output). ``refuses(segment, a, b)`` is the guard
used by calibration tooling: a contrast whose two members the configured segmenter cannot tell apart must not be
calibrated or scored through it.

A segmenter is a Python callable ``f(str) -> list[str]`` (``load("package.module:function", path=...)``) or a shell
command reading one phone per line on stdin and writing one space-separated segmentation per line
(``command_segmenter``).
"""
from __future__ import annotations

import collections
import importlib
import subprocess
import sys
import unicodedata

from . import __version__
from .verdict import FAIL, INFO, PASS, Finding


def load(spec: str, path: str | None = None):
    """``package.module:function`` -> the callable (``path`` is put on sys.path first)."""
    if path and path not in sys.path:
        sys.path.insert(0, path)
    mod, _, fn = spec.partition(":")
    if not fn:
        raise ValueError("segmenter spec must be package.module:function")
    return getattr(importlib.import_module(mod), fn)


def command_segmenter(cmd: list):
    """A segmenter backed by a command: phones on stdin (one per line), segmentations on stdout (same order)."""
    def run_many(phones: list) -> list:
        out = subprocess.run(cmd, input="\n".join(phones) + "\n", capture_output=True, text=True, check=True).stdout
        lines = out.splitlines()
        if len(lines) != len(phones):
            raise ValueError(f"segmenter command returned {len(lines)} lines for {len(phones)} phones")
        return [ln.split() for ln in lines]
    run_many.batch = True
    return run_many


TIES = {"͡", "͜"}


def _marks(p: str) -> set:
    return {c for c in unicodedata.normalize("NFD", p) if unicodedata.combining(c) or
            unicodedata.category(c) in ("Lm", "Sk") or c in "ːˑ˥˦˧˨˩"}


def _segment_all(segment, phones: list) -> dict:
    if getattr(segment, "batch", False):
        return {p: tuple(s) for p, s in zip(phones, segment(phones))}
    return {p: tuple(segment(p)) for p in phones}


def check(segment, inventory: dict, name: str = "segmenter") -> dict:
    """The report (pure apart from calling the segmenter). ``inventory``: {labelled phone: token count}."""
    phones = sorted(inventory)
    seg = _segment_all(segment, phones)
    groups = collections.defaultdict(list)
    for p in phones:
        groups[seg[p]].append(p)
    collapses, by_mark = [], collections.Counter()
    by_mark_pairs = collections.defaultdict(list)
    deleted = sorted((p for p in phones if not seg[p]), key=lambda p: -inventory[p])
    for s, ps in sorted(groups.items(), key=lambda kv: -sum(inventory[p] for p in kv[1])):
        if not s or len({unicodedata.normalize("NFC", p) for p in ps}) < 2:
            continue
        ps = sorted(ps, key=lambda p: (-inventory[p], p))
        plain = min(ps, key=lambda p: (len(_marks(p) - TIES), -inventory[p]))
        lost = {}
        for p in ps:
            if unicodedata.normalize("NFC", p) == unicodedata.normalize("NFC", plain):
                continue
            m = sorted((_marks(p) - _marks(plain)) - TIES) or sorted(
                set(unicodedata.normalize("NFD", p)) - set(unicodedata.normalize("NFD", plain)))
            lost[p] = [f"{c} {unicodedata.name(c, '?')}" for c in m]
            for c in lost[p]:
                by_mark[c] += inventory[p]
                by_mark_pairs[c].append(f"{p}/{plain}")
        nfc_plain = unicodedata.normalize("NFC", plain)
        merged = sum(inventory[p] for p in ps if unicodedata.normalize("NFC", p) != nfc_plain)
        collapses.append({"segment": list(s), "phones": ps, "tokens": {p: inventory[p] for p in ps},
                          "marks_lost": {p: v for p, v in lost.items() if v}, "into": plain, "tokens_merged": merged})
    fs = []
    if deleted:
        fs.append(Finding("segmenter.deletes", FAIL, f"{name} returns nothing for {len(deleted)} labelled phones "
                          f"({sum(inventory[p] for p in deleted)} tokens): they vanish from every score",
                          "map them to a segment or declare them out of scope", examples=deleted[:10],
                          value=len(deleted)))
    if collapses:
        fs.append(Finding("segmenter.collapse", FAIL,
                          f"{name} maps {sum(len(c['phones']) for c in collapses)} distinct labelled phones onto "
                          f"{len(collapses)} segments; {sum(c['tokens_merged'] for c in collapses)} label tokens are "
                          "scored as another phone", "do not score or calibrate any collapsed contrast through this "
                          "segmenter; keep the marks, or declare the merge explicitly",
                          examples=[" = ".join(c["phones"]) for c in collapses[:8]],
                          value=len(collapses)))
    if not collapses and not deleted:
        fs.append(Finding("segmenter.collapse", PASS, f"{name}: every labelled phone keeps its own segment",
                          kind="info"))
    return {"tool": "stit", "version": __version__, "kind": "segmenter_check", "segmenter": name,
            "phones": len(phones), "collapses": collapses,
            "deleted": [{"phone": p, "tokens": inventory[p]} for p in deleted],
            "marks": [{"mark": m, "tokens": n, "contrasts": sorted(set(by_mark_pairs[m]))[:20]}
                      for m, n in by_mark.most_common()],
            "findings": [f.to_dict() for f in fs], "verdict": FAIL if collapses or deleted else PASS}


def refuses(segment, a: str, b: str) -> str | None:
    """Why a contrast a / b must not be calibrated or scored through ``segment`` (None when it can be)."""
    s = _segment_all(segment, [a, b])
    if s[a] == s[b]:
        return f"the segmenter maps {a} and {b} to the same segments {list(s[a])}: the contrast is invisible to it"
    return None


def inventory_from_manifest(rows) -> dict:
    """{labelled phone: tokens} from rows {"ipa"} (``stit.inventory.label_phones`` segmentation) (pure)."""
    from .inventory import label_phones
    inv = collections.Counter()
    for r in rows:
        for w in (r.get("ipa") or "").split():
            inv.update(label_phones(w)[0])
    return dict(inv)


def text_lines(rep: dict, T) -> list:
    rows = [{"segment": " ".join(c["segment"]), "phones": " ".join(c["phones"]), "tokens_merged": c["tokens_merged"],
             "into": c["into"]} for c in rep["collapses"][:40]]
    out = [f"{rep['segmenter']}: {rep['phones']} labelled phones, {len(rep['collapses'])} collapsed segments"]
    out += T(rows, ["segment", "phones", "tokens_merged", "into"])
    out += T([{"mark": m["mark"], "tokens": m["tokens"], "contrasts": " ".join(m["contrasts"][:6])}
              for m in rep["marks"]], ["mark", "tokens", "contrasts"])
    if not rep["collapses"]:
        out.append(f"{INFO}: no collapse")
    return out


def contract_diff(segment, phones: list, carrier: str = "a{}a") -> dict:
    """Where a segmenter disagrees with the STIT contract (``stit.ipa-seg/1``) (pure apart from calling it): every
    phone is segmented inside ``carrier`` by both. Kinds: ``drops`` (characters missing from the joined output),
    ``splits`` (the phone becomes several segments where the contract has one), ``moves`` (a mark attaches to another
    segment), ``rewrites`` (same boundaries, other characters, e.g. a decomposed or canonicalised letter)."""
    from .segmentation import segment_word
    strings = [carrier.format(p) for p in phones]
    got = _segment_all(segment, strings)
    out = {"agree": 0, "disagreements": []}
    for p, w in zip(phones, strings):
        a = [unicodedata.normalize("NFC", x) for x in got[w]]
        c = segment_word(w)
        if a == c:
            out["agree"] += 1
            continue
        ja, jc = unicodedata.normalize("NFD", "".join(a)), unicodedata.normalize("NFD", "".join(c))
        kind = "drops" if sorted(ja) != sorted(jc) else "splits" if len(a) > len(c) else \
            "moves" if len(a) == len(c) and a != c and [len(x) for x in a] != [len(x) for x in c] else \
            "rewrites" if len(a) == len(c) else "merges"
        out["disagreements"].append({"phone": p, "kind": kind, "segmenter": a, "contract": c})
    out["by_kind"] = dict(collections.Counter(d["kind"] for d in out["disagreements"]))
    return out
