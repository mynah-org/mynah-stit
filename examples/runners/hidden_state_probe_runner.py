#!/usr/bin/env python3
"""Hidden-state probe runner: a linear probe on a CTC phone model's hidden states, scored at forced-aligned phone
positions, written as contrast tokens for ``stit contrast-validate`` (research example, not part of the package).

What it does per utterance (real speech for calibration, generated speech for scoring):
1. the expected IPA is segmented (``stit.ctc_tail.expected_phones``) and mapped to the model's tokens through the
   recorded rules of ``stit.ctc_tail.map_phones`` (an unmapped phone makes the utterance ABSTAIN: never dropped
   silently);
2. a CTC Viterbi alignment (``stit.ctc_tail.viterbi_states``) of those tokens gives each phone its frames; the centre
   frame +- 1 (60 ms) of the hidden layer the probe was fitted on is averaged;
3. the probe (``probe_<marked>_<plain>_L<layer>.npz`` with standardisation ``mu``, ``sd``, direction ``w`` and bias
   ``b``, as written by a linear-discriminant calibration) gives a score; higher = the marked member.

The alignment uses the EXPECTED phones, so a token's position comes from the labels: on generated speech that is the
requested phone, on real speech the transcript's. The recogniser decides only timing here, never the class.

Output (``--out``), one JSON object per probed token:
    {"cls": "marked" | "plain", "value": score, "word": IPA word, "context": position in the word,
     "corpus": speaker group A | B (stable hash of the speaker id: the unseen-speaker split), "speaker": id,
     "item": utterance id, "pair": "ʈ|t", "layer": 12, "symbol": "ʈ"}
Run ``stit contrast-validate`` on the tokens of one pair to get calibration cells (word-bootstrap AUC, permutation
null, unseen word, unseen speaker group). Needs torch, transformers and scipy.

usage: hidden_state_probe_runner.py --manifest EVAL.jsonl --model-dir DIR --probe-dir DIR --out TOKENS.jsonl
       [--pairs "ʈ:t,ɖ:d"] [--layer N | per pair from calibration.json] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def group(speaker: str) -> str:
    return "A" if int(hashlib.sha256(str(speaker).encode()).hexdigest(), 16) % 2 == 0 else "B"


def position(j: int, n: int) -> str:
    return "initial" if j == 0 else "final" if j == n - 1 else "medial"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--probe-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", help="marked:plain list (default: every pair in calibration.json)")
    ap.add_argument("--layer", type=int, help="one layer for every pair (default: calibration.json's best held-out)")
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--ipa-field", default="ipa")
    ap.add_argument("--speaker-field", default="speaker")
    ap.add_argument("--item-field", default="filename")
    ap.add_argument("--segmenter", help="package.module:function that the downstream scoring uses: a pair it maps "
                    "to one segment is refused (stit.segcheck.refuses)")
    ap.add_argument("--segmenter-path")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    from stit import segmentation as SEG
    from stit.ctc_tail import map_phones, viterbi_states
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    cal = json.loads((a.probe_dir / "calibration.json").read_text(encoding="utf-8"))
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",")] if a.pairs else \
        [tuple(k.split("|")) for k in cal["pairs"]]
    probes = {}
    if a.segmenter:
        from stit.segcheck import load, refuses
        seg = load(a.segmenter, a.segmenter_path)
        kept = []
        for want, avoid in pairs:
            why = refuses(seg, want, avoid)
            if why:
                print(f"refuse pair {want}|{avoid}: {why}", flush=True)
            else:
                kept.append((want, avoid))
        pairs = kept
    for want, avoid in pairs:
        cell = cal["pairs"].get(f"{want}|{avoid}") or {}
        aucs = {k: v["heldout"] for k, v in (cell.get("auc") or {}).items() if k != "band"}
        L = a.layer if a.layer is not None else (int(max(aucs, key=aucs.get)[1:]) if aucs else None)
        f = a.probe_dir / f"probe_{want}_{avoid}_L{L}.npz"
        if L is None or not f.exists():
            print(f"skip pair {want}|{avoid}: no probe file {f.name}", flush=True)
            continue
        z = np.load(f)
        probes[(want, avoid)] = {"layer": L, "mu": z["mu"], "sd": z["sd"], "w": z["w"], "b": float(z["b"]),
                                 "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    sym = {s: p for p in probes for s in p}
    fx = Wav2Vec2FeatureExtractor.from_pretrained(a.model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(a.model_dir).eval()
    vocab = json.loads((a.model_dir / "vocab.json").read_text(encoding="utf-8"))
    blank = int(vocab.get("<pad>", 0))
    inv = {k: int(v) for k, v in vocab.items() if not k.startswith("<") and k != "|"}
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()]
    if a.limit:
        rows = rows[: a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"utterances": 0, "abstained_unmapped": 0, "abstained_alignment": 0, "tokens": 0, "unlocated": 0}
    with open(a.out, "w", encoding="utf-8") as fo:
        for n, r in enumerate(rows):
            words = r[a.ipa_field].split()
            phones, wmap = [], []
            for wi, w in enumerate(words):
                ph = SEG.segments(w, ["ascii_g", "untie", "ignore_stress", "ignore_tone"])   # stit.ipa-seg/1
                phones += ph
                wmap += [(wi, k, len(ph)) for k in range(len(ph))]
            if not any(p.replace("ː", "") in sym for p in phones):
                continue
            m = map_phones(phones, inv, {"rules": ["exact", "equiv", "unlength", "split", "strip_marks"],
                                         "equiv": {"ʲ": []}})
            stats["utterances"] += 1
            if m["unmapped"]:
                stats["abstained_unmapped"] += 1
                continue
            x, sr = sf.read(r[a.audio_field], dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != 16000:
                x = resample_poly(x, 16000, sr).astype("float32")
            out = model(fx(x, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True)
            lp = torch.log_softmax(out.logits[0].float(), -1).numpy()
            path = viterbi_states(lp, m["ids"], blank)
            if path is None:
                stats["abstained_alignment"] += 1
                continue
            frames: dict = {}
            for t, s in enumerate(path):
                if s >= 0:
                    frames.setdefault(m["owner"][s], []).append(t)
            hs = out.hidden_states
            T = hs[0].shape[1]
            for j, p in enumerate(phones):
                base = p.replace("ː", "")
                if base not in sym:
                    continue
                pr_key = sym[base]
                pr = probes[pr_key]
                fr = frames.get(j)
                if not fr:
                    stats["unlocated"] += 1
                    continue
                c = fr[len(fr) // 2]
                if not 1 <= c < T - 1:
                    stats["unlocated"] += 1
                    continue
                v = hs[pr["layer"]][0, c - 1:c + 2].mean(0).numpy()
                score = float(((v - pr["mu"]) / pr["sd"]) @ pr["w"] + pr["b"])
                wi, k, nw = wmap[j]
                spk = str(r.get(a.speaker_field, "?"))
                fo.write(json.dumps({"cls": "marked" if base == pr_key[0] else "plain", "value": round(score, 5),
                                     "word": words[wi], "context": position(k, nw), "corpus": group(spk),
                                     "speaker": spk, "item": str(r.get(a.item_field, n)),
                                     "pair": f"{pr_key[0]}|{pr_key[1]}", "layer": pr["layer"], "symbol": base,
                                     "probe_sha256": pr["sha256"]}, ensure_ascii=False) + "\n")
                stats["tokens"] += 1
            if n % 25 == 0:
                print(n, len(rows), stats, flush=True)
    print(json.dumps(stats, ensure_ascii=False))
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
