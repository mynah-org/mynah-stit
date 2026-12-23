#!/usr/bin/env python3
"""ZIPA (Zipformer CTC, ONNX) phone recogniser runner: audio -> ``stit.recognition/0`` (research example, optional).

An independent phone recogniser next to the wav2vec2 one of ``phone_recognizer_runner.py``: another architecture
(Zipformer on 80-bin filterbanks, no self-supervised encoder), another training set. Use it where the wav2vec2
recogniser is circular or related for a system (``stit.independence``), and as a second instrument whose
calibration cells are reported NEXT TO the first one's, never merged with them. Two recognisers agreeing is not a
calibration.

Licences (checked upstream 2026-12-09; check again before any redistribution): code MIT (lingjzhu/zipa); weights
CC BY 4.0 for the checkpoints WITHOUT "ns" in their name; the "ns" checkpoints are CC BY-NC-SA 4.0 and this runner
refuses them unless ``--allow-noncommercial`` is given. Nothing from upstream is copied here except the documented
front-end parameters (80 mel bins, no dither, snip_edges false) and the tensor names ``x`` / ``x_lens``.

The model emits character-level IPA pieces (length mark, aspiration and other modifiers are pieces of their own).
``phones`` joins every modifier / combining piece to the phone before it and nothing else: no equivalence, no
re-labelling. The raw pieces are kept in ``pieces``. Affricates written without a tie bar stay two phones: whether a
feature is measurable with this recogniser is what calibration says, not this file.

``times`` are frame spans scaled by (audio duration / output frames): approximate, CTC spikes. ``confidence`` is the
mean posterior of the phone's frames when the output rows are log-probabilities (checked per file), else null.

Resumable: items already in ``--out`` (same item and system) are skipped. CPU. Needs onnxruntime, torch, lhotse,
soundfile and scipy in the runner's own environment (none of them is a stit dependency).

usage: zipa_onnx_runner.py --manifest M.jsonl --model model.onnx --tokens tokens.txt --name zipa-small-crctc-500k
       --out REC.jsonl [--audio-field audio] [--item-field filename] [--system real] [--threads 6] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

SCHEMA = "stit.recognition/0"
SPECIAL = {"<blk>", "<sos/eos>", "<unk>", "▁"}
TIES = {"͡", "͜"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tokens(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tok, idx = line.rsplit(" ", 1)
            out[int(idx)] = tok
    return out


def is_modifier(piece: str) -> bool:
    """A piece that belongs to the phone before it: combining marks, modifier letters (aspiration, length,
    labialisation ...), tie bars (pure)."""
    return bool(piece) and all(unicodedata.category(c) in ("Mn", "Lm", "Sk") or c in TIES for c in piece)


def join_pieces(pieces: list, spans: list) -> tuple:
    """Character pieces -> phones: modifiers attach to the previous phone; a tie bar also takes the next piece.
    Returns (phones, [first_frame, last_frame] per phone) (pure)."""
    phones, out_spans, tie_open = [], [], False
    for piece, (a, b) in zip(pieces, spans):
        if phones and (is_modifier(piece) or tie_open):
            phones[-1] += piece
            out_spans[-1][1] = b
        else:
            phones.append(piece)
            out_spans.append([a, b])
        tie_open = piece[-1:] in TIES
    return phones, out_spans


def greedy(logits, tokens: dict, blank: int = 0) -> tuple:
    """Greedy CTC over a [frames, vocab] array -> (pieces, frame spans, per-piece mean max value) (pure but numpy)."""
    ids = logits.argmax(-1)
    best = logits.max(-1)
    pieces, spans, vals = [], [], []
    prev = blank
    for t, i in enumerate(ids.tolist()):
        if i != blank and i == prev and pieces:
            spans[-1][1] = t
            vals[-1].append(float(best[t]))
        elif i != blank:
            tok = tokens.get(i, "<unk>")
            if tok in SPECIAL:
                prev = i
                continue
            pieces.append(tok)
            spans.append([t, t])
            vals.append([float(best[t])])
        prev = i
    return pieces, spans, vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, action="append")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--tokens", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--item-field", default="item")
    ap.add_argument("--system", default="real")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-noncommercial", action="store_true")
    a = ap.parse_args()
    if "-ns" in a.name and not a.allow_noncommercial:
        print("the 'ns' ZIPA checkpoints are CC BY-NC-SA 4.0; pass --allow-noncommercial for research use",
              file=sys.stderr)
        return 3

    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torch
    from lhotse.features.kaldi.extractors import Fbank, FbankConfig
    from scipy.signal import resample_poly

    torch.set_num_threads(a.threads)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = a.threads
    session = ort.InferenceSession(str(a.model), sess_options=opts, providers=["CPUExecutionProvider"])
    fbank = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
    tokens = load_tokens(a.tokens)
    recogniser = {"name": a.name, "version": "onnx", "weights_sha256": sha256_file(a.model),
                  "tokens_sha256": sha256_file(a.tokens), "decoder": "ctc-greedy", "derived_from": [],
                  "frontend": "kaldi-fbank-80"}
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
                key = str(r[a.item_field])
                if key not in seen:
                    seen.add(key)
                    rows.append((key, r))
    if a.limit:
        rows = rows[:a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("a", encoding="utf-8") as f:
        for key, r in rows:
            if (key, a.system) in done:
                continue
            rec = {"schema": SCHEMA, "item": key, "system": a.system, "recogniser": recogniser, "status": "MEASURED",
                   "reason": "", "phones": None, "times": None, "confidence": None, "audio_sha256": None}
            try:
                path = Path(r[a.audio_field])
                x, sr = sf.read(str(path), dtype="float32", always_2d=True)
                x = x[:, 0]
                if sr != 16000:
                    x = resample_poly(x, 16000, sr).astype("float32")
                if x.size < 1600:
                    rec.update(status="ABSTAINED", reason=f"audio shorter than 0.1 s ({x.size} samples)")
                else:
                    feats = fbank.extract_batch([torch.from_numpy(x).unsqueeze(0)],
                                                sampling_rate=16000)[0].unsqueeze(0)
                    out = session.run(None, {"x": feats.numpy(),
                                             "x_lens": np.array([feats.shape[1]], dtype=np.int64)})[0][0]
                    pieces, spans, vals = greedy(out, tokens)
                    phones, pspans = join_pieces(pieces, spans)
                    sec = (x.size / 16000) / max(out.shape[0], 1)
                    logp = bool(np.all(out <= 1e-4) and abs(float(np.exp(out[0]).sum()) - 1.0) < 1e-2)
                    conf = None
                    if logp:
                        conf, k = [], 0
                        for _ph, (p0, p1) in zip(phones, pspans):
                            vs = []
                            while k < len(spans) and spans[k][0] >= p0 and spans[k][1] <= p1:
                                vs += vals[k]
                                k += 1
                            conf.append(round(float(np.exp(np.mean(vs))), 4) if vs else None)
                    rec.update(phones=phones, pieces=pieces, confidence=conf, audio_sha256=sha256_file(path),
                               times=[[round(p0 * sec, 3), round((p1 + 1) * sec, 3)] for p0, p1 in pspans])
            except Exception as e:  # one unreadable file must not stop the run; it is an ERROR record, not a skip
                rec.update(status="ERROR", reason=f"{type(e).__name__}: {e}"[:300], phones=None, times=None,
                           confidence=None)
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            n += 1
    print(json.dumps({"status": "COMPLETE", "written": n, "skipped_done": len(rows) - n, "recogniser": recogniser}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
