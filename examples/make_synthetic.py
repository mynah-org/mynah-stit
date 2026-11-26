"""Write a small synthetic dataset (sine-tone "speech" in silence) to try stit without real audio.

    python examples/make_synthetic.py OUT_DIR [EXTRA_TAIL_SEC]

Creates OUT_DIR/train.jsonl, OUT_DIR/valid.jsonl and OUT_DIR/audio/*.wav with three groups:
  aa  clean rows: the last aligned word ends where the tone ends
  bb  a late aligner: the last word ends 0.5 s after the tone (the EOS target keeps ~0.7 s of silence)
  cc  rows with precomputed latents listed but the audio missing (the hard failure)
and a validation file that repeats one training row (train / valid overlap). EXTRA_TAIL_SEC (default 0) appends
silence to every file, to try `stit compare` on two versions of the same data.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
ISLANDS = [(0.3, 1.2), (1.5, 2.6), (2.9, 4.0)]
WORDS = ["pa", "tɛ", "kʊ"]
TEXT = " ".join(WORDS)


def tone(path, seconds):
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros_like(t, dtype=np.float32)
    for a, b in ISLANDS:
        m = (t >= a) & (t < b)
        x[m] = 0.3 * np.sin(2 * np.pi * 220 * t[m])
    sf.write(str(path), x, SR)


def safetensors(path, frames, dim=32):
    """A minimal valid safetensors file holding zeros of shape [frames, dim] (float32), written with the stdlib."""
    n = frames * dim * 4
    h = json.dumps({"latents": {"dtype": "F32", "shape": [frames, dim], "data_offsets": [0, n]}}).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + bytes(n))


def words(shift=0.0):
    w = [{"word": WORDS[i], "start": a, "end": b} for i, (a, b) in enumerate(ISLANDS)]
    w[-1]["end"] = round(w[-1]["end"] + shift, 3)
    return w


def main(out: str, tail: float = 0.0) -> None:
    root = Path(out)
    (root / "audio").mkdir(parents=True, exist_ok=True)
    (root / "latents").mkdir(exist_ok=True)
    rows = []
    for i in range(8):
        tone(root / "audio" / f"aa_{i}.wav", 4.3 + tail)
        rows.append({"path": f"audio/aa_{i}.wav", "duration": 4.3 + tail, "transcript": TEXT, "words": words(),
                     "lang": "aa", "corpus": "books"})
        tone(root / "audio" / f"bb_{i}.wav", 6.0 + tail)
        rows.append({"path": f"audio/bb_{i}.wav", "duration": 6.0 + tail, "transcript": TEXT, "words": words(0.5),
                     "lang": "bb", "corpus": "clips"})
    for i in range(3):
        safetensors(root / "latents" / f"cc_{i}.safetensors", 54)          # 4.3 s x 12.5 frames/s
        rows.append({"path": f"audio/cc_{i}.wav", "duration": 4.3, "transcript": TEXT, "words": words(),
                     "latents_file": f"latents/cc_{i}.safetensors", "lang": "cc", "corpus": "books"})
    with open(root / "train.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(root / "valid.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(rows[0]) + "\n")
    print(f"wrote {len(rows)} rows to {root / 'train.jsonl'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic", float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
