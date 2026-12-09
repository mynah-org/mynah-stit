#!/usr/bin/env python3
"""Allophant runner: audio -> ``stit.recognition/0`` with articulatory attribute tiers (research example, optional).

Allophant composes phone scores from supervised articulatory attribute classifiers, so its phone inventory is an
INPUT: with a language's inventory it can emit phones a fixed-vocabulary recogniser has no symbol for (clicks,
ejectives, implosives, aspirated stops). Whether it does so reliably is what calibration on real speech says
(``stit.phonetics.calibrate``, unchanged thresholds), not this file.

One record per file. ``phones`` is the phoneme tier decoded against the language inventory, untouched. Every other
tier the checkpoint supports is stored under ``tiers`` (attribute name -> decoded value sequence). Tiers are separate
CTC decodes: they are not aligned to ``phones`` position by position, and nothing here pretends they are.

``inventory_source`` in each record says where the inventory came from: the model's own database for the language
code, or the phones of the manifest's expected IPA that the database knows (``--inventory-from-reference``; the
phones it does not know are listed in ``inventory_dropped`` and can never be emitted: UNSUPPORTED for those).
The database spells phones its own way (no tie bars, clicks with their accompaniment as a base letter); the two
spelling rules of ``to_database`` are applied on the way in and undone on the way out, nothing else.
An inventory taken from the reference tells the recogniser which phones to expect: a hit is then weaker evidence
than with a language-level inventory, and the record says which was used.

Lineage for ``stit.independence``: the released checkpoints are fine-tuned from XLS-R 300M (declared in
``derived_from``). Licences (checked upstream 2026-12-09): code MIT, weights Apache-2.0 on the model card.

Resumable: items already in ``--out`` are skipped. CPU. Needs ``allophant``, torch, soundfile and scipy in the runner's
own environment (none is a stit dependency).

usage: allophant_runner.py --manifest M.jsonl --out REC.jsonl [--model kgnlp/allophant] [--lang-field language]
       [--item-field item] [--audio-field audio] [--ipa-field ipa] [--inventory-from-reference] [--system real]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCHEMA = "stit.recognition/0"


CLICKS = "ǀǁǃǂʘ"
TIES = "͜͡"
CLICK_ACCOMPANIMENT = {"": "k", "ᵑ": "ŋ", "ᶢ": "ɡ"}


def to_database(phone: str) -> str:
    """Our IPA spelling -> the spelling convention of the model's phone database (PHOIBLE style), pure.

    Only two spelling rules, both one-to-one on the phones they touch: tie bars are not written (t͡s -> ts), and a
    click carries its velar accompaniment as a base letter (ǁ -> kǁ, ᵑǁ -> ŋǁ, ᶢǁ -> ɡǁ, ǃʰ -> kǃʰ). Whether the
    database then knows the result is checked by the caller; nothing is guessed for a phone it does not know.
    """
    p = "".join(c for c in phone if c not in TIES)
    for i, c in enumerate(p):
        if c in CLICKS:
            if p[:i] in CLICK_ACCOMPANIMENT:
                p = CLICK_ACCOMPANIMENT[p[:i]] + p[i:]
            break
    return p


def reference_inventory(ipa_phones: list, known) -> tuple:
    """Expected phones -> (ours -> database spelling for the ones the database knows, dropped phones), pure.

    A phone is dropped when the database does not know its spelling, or when its database spelling is already
    taken by another expected phone (the way back would be ambiguous)."""
    keep, drop, taken = {}, [], set()
    for p in dict.fromkeys(ipa_phones):
        d = to_database(p)
        if d in known and d not in taken:
            keep[p] = d
            taken.add(d)
        else:
            drop.append(p)
    return keep, drop


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, action="append")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="kgnlp/allophant")
    ap.add_argument("--item-field", default="item")
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--lang-field", default="language")
    ap.add_argument("--ipa-field", default="ipa")
    ap.add_argument("--system", default="real")
    ap.add_argument("--inventory-from-reference", action="store_true")
    ap.add_argument("--stit-src", help="path with the stit package (only for --inventory-from-reference segmentation)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    try:  # allophant 1.0.0 imports a typing name from its pandas 1.x location; pandas 2 moved it (typing only)
        import pandas._typing as _pt
        import pandas.io.parsers.readers as _pr
        if not hasattr(_pr, "ReadCsvBuffer"):
            _pr.ReadCsvBuffer = _pt.ReadCsvBuffer
    except Exception:
        pass
    from allophant import predictions
    from allophant.dataset_processing import Batch
    from allophant.estimator import Estimator

    torch.set_num_threads(a.threads)
    model, indexer = Estimator.restore(a.model, device="cpu")
    features = list(indexer.feature_names)
    table = indexer.full_attributes                 # every phone of the database, not only the training languages
    known = set(table.phonemes)
    recogniser = {"name": a.model.split("/")[-1], "version": "hf", "decoder": "ctc-greedy-compositional",
                  "derived_from": ["facebook/wav2vec2-xls-r-300m"], "tiers": features}
    segment = None
    if a.inventory_from_reference:
        if a.stit_src:
            sys.path.insert(0, a.stit_src)
        from stit.phonemes import phones as segment  # stdlib-only module

    done = set()
    if a.out.exists():
        for line in a.out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["item"], r["system"]))
    rows, seen = [], set()
    for m in a.manifest:
        for line in Path(m).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                k = str(r[a.item_field])
                if k not in seen:
                    seen.add(k)
                    rows.append((k, r))
    if a.limit:
        rows = rows[:a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    lang_inv: dict = {}
    n = 0
    with a.out.open("a", encoding="utf-8") as f:
        for key, r in rows:
            if (key, a.system) in done:
                continue
            rec = {"schema": SCHEMA, "item": key, "system": a.system, "recogniser": recogniser, "status": "MEASURED",
                   "reason": "", "phones": None, "times": None, "confidence": None}
            try:
                lang = str(r.get(a.lang_field) or "")
                if a.inventory_from_reference:
                    words = str(r[a.ipa_field]).split()
                    expected = [p for w in words for p in segment(w, prefix=True)]   # ᵑǀ is one phone
                    mapping, dropped = reference_inventory(expected, known)
                    inventory, back = list(mapping.values()), {d: p for p, d in mapping.items()}
                    source = "reference"
                else:
                    if lang not in lang_inv:
                        lang_inv[lang] = list(indexer.phoneme_inventory(lang))
                    inventory, dropped, source, back = lang_inv[lang], [], f"database:{lang}", {}
                if not inventory:
                    raise ValueError("empty inventory")
                x, sr = sf.read(str(r[a.audio_field]), dtype="float32", always_2d=True)
                x = x[:, 0]
                if sr != model.sample_rate:
                    x = resample_poly(x, model.sample_rate, sr).astype("float32")
                audio = torch.from_numpy(x).unsqueeze(0)
                batch = Batch(audio, torch.tensor([audio.shape[1]]), torch.zeros(1))
                with torch.no_grad():
                    outputs = model.predict(batch.to("cpu"), indexer.composition_feature_matrix(inventory).to("cpu"))
                inv_indexer = table.subset(inventory)
                decoders = predictions.feature_decoders(inv_indexer, feature_names=features)
                tiers = {}
                for name, decoder in decoders.items():
                    [[hyp]] = decoder(outputs.outputs[name].transpose(1, 0), outputs.lengths)
                    vals = inv_indexer.feature_values(name, hyp.tokens - 1)
                    tiers[name] = [str(v) for v in vals]
                phones = tiers.pop("phoneme", None)
                phones = tiers.pop("phonemes", phones)          # the tier name differs between checkpoints
                if phones is not None:
                    phones = [back.get(p, p) for p in phones]   # back to the manifest's spelling
                rec.update(phones=phones, tiers=tiers, inventory_source=source,
                           inventory_size=len(inventory), inventory_dropped=dropped)
                if rec["phones"] is None:
                    rec.update(status="ABSTAINED", reason="the checkpoint has no phoneme tier")
            except Exception as e:  # an unsupported language or unreadable file is a recorded abstention, not a skip
                rec.update(status="ABSTAINED" if isinstance(e, (KeyError, ValueError)) else "ERROR",
                           reason=f"{type(e).__name__}: {e}"[:300], phones=None)
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            n += 1
    print(json.dumps({"status": "COMPLETE", "written": n, "recogniser": recogniser}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
