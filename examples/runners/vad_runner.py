#!/usr/bin/env python3
"""Silero VAD (ONNX) runner: voice activity per file as ``stit.observation/0`` (research example, not in the package).

Purpose: a cross-check of stit's energy estimates (``stit.acoustic``: ``lead_s_est``, ``trail_s_est``,
``speech_share_est``) against a neural VAD on the same files. Needs ``onnxruntime`` and the Silero VAD v5 ONNX file
(MIT, https://github.com/snakers4/silero-vad; pass ``--model`` and its sha256 is recorded in the evaluator identity).

Per file (16 kHz mono, 512-sample chunks with the model's 64-sample context; speech starts above ``--threshold``
and ends below ``threshold - 0.15``; speech runs shorter than 250 ms dropped, silences shorter than 100 ms filled):
``vad_speech_s``, ``vad_speech_share``, ``vad_lead_s``, ``vad_trail_s``, ``vad_segments``. A file without speech
gives ``vad_speech_s`` 0 and ABSTAINED lead / trail.

usage: vad_runner.py --manifest M.jsonl --model silero_vad.onnx --out obs.jsonl [--audio-field path]
       [--item-field path] [--system real] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def probs(sess, x, sr=16000):
    import numpy as np
    state = np.zeros((2, 1, 128), np.float32)
    ctx = np.zeros((1, 64), np.float32)
    out = []
    for i in range(0, len(x) - 511, 512):
        chunk = np.concatenate([ctx, x[i:i + 512][None, :]], axis=1).astype(np.float32)
        p, state = sess.run(None, {"input": chunk, "state": state, "sr": np.array(sr, dtype=np.int64)})
        ctx = chunk[:, -64:]
        out.append(float(p.reshape(-1)[0]))
    return out


def segments(pr, hop=0.032, thr=0.5, min_speech=0.25, min_sil=0.1):
    neg, on, segs, start = thr - 0.15, False, [], 0
    for i, p in enumerate(pr):
        if not on and p >= thr:
            on, start = True, i
        elif on and p < neg:
            on = False
            segs.append([start * hop, i * hop])
    if on:
        segs.append([start * hop, len(pr) * hop])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_sil:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    return [s for s in merged if s[1] - s[0] >= min_speech]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--item-field", default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--lang-field", default="lang")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf

    from stit import observation as O
    sess = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    sha = hashlib.sha256(a.model.read_bytes()).hexdigest()
    ev = {"name": "silero_vad_onnx", "version": "5", "weights_sha256": sha,
          "config_sha256": O.config_sha256({"threshold": a.threshold, "min_speech": 0.25, "min_sil": 0.1})}
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()][: a.limit]
    out = []
    for r in rows:
        item = str(r[a.item_field]) if a.item_field else str(r.get("item"))
        system = a.system or r.get("system", "real")
        lang = r.get(a.lang_field)
        try:
            x, sr = sf.read(r[a.audio_field], dtype="float32", always_2d=True)
            x = x.mean(1)
            if sr != 16000:
                x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)),
                              x).astype(np.float32)
            dur = len(x) / 16000
            segs = segments(probs(sess, x), thr=a.threshold)
            sp = sum(e - s for s, e in segs)
            vals = {"vad_speech_s": round(sp, 3), "vad_speech_share": round(sp / dur, 4) if dur else None,
                    "vad_segments": len(segs), "vad_lead_s": round(segs[0][0], 3) if segs else None,
                    "vad_trail_s": round(max(0.0, dur - segs[-1][1]), 3) if segs else None}
            for k, v in vals.items():
                out.append(O.make(item, system, ev, k, v, O.MEASURED if v is not None else O.ABSTAINED,
                                  "" if v is not None else "no speech found", "s" if k.endswith("_s") else None,
                                  lang=lang))
        except Exception as e:                           # noqa: BLE001 (one file, reported)
            out.append(O.make(item, system, ev, "vad_speech_s", None, O.ERROR, f"{type(e).__name__}: {e}"[:160],
                              lang=lang))
    O.dump(out, str(a.out))
    print(json.dumps({"files": len(rows), "observations": len(out), "model_sha256": sha}))
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
