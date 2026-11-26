"""Write a small synthetic dataset (sine-tone "speech" in silence) to try stit without real audio.

    python examples/make_synthetic.py OUT_DIR [EXTRA_TAIL_SEC]

Creates OUT_DIR/train.jsonl, OUT_DIR/valid.jsonl and OUT_DIR/audio/*.wav with three groups:
  aa  clean rows: the last aligned word ends where the tone ends
  bb  a late aligner: the last word ends 0.5 s after the tone (the EOS target keeps ~0.7 s of silence)
  cc  rows with precomputed latents listed but the audio missing (the hard failure)
and a validation file that repeats one training row (train / valid overlap). EXTRA_TAIL_SEC (default 0) appends
silence to every file, to try `stit compare` on two versions of the same data.

OUT_DIR/accounting/ holds small JSON inputs for the supervision and evaluation-accounting commands, each with one
planted problem: batches.jsonl (one padded crop: eos-positives FAIL), stages.jsonl (group cc never reaches the loss:
supervision FAIL), attempted.json + run_a.json / run_b.json (run_b lost two failed items: universe WARNING),
fit.jsonl / final.jsonl (one shared sentence: partitions FAIL) and margin.jsonl (eos-margin, one empty generation).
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
    accounting(root / "accounting")
    print(f"wrote {len(rows)} rows to {root / 'train.jsonl'} and accounting inputs to {root / 'accounting'}")


def jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def accounting(d: Path) -> None:
    """Small inputs for supervision, eos-positives, universe, partitions and eos-margin (no audio)."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    batches = []
    for _ in range(40):
        fr = sorted(int(x) for x in rng.integers(20, 300, size=8))
        batches.append({"frames": fr, "cropped": [False] * 8, "lang": ["aa", "bb"] * 4, "T": fr[-1]})
    batches[0]["cropped"][-1], batches[0]["T"] = True, batches[0]["frames"][-1] + 1      # a padded crop: FAIL
    jsonl(d / "batches.jsonl", batches)
    stages = [{"stage": "nominal", "lang": g, "count": 100, "seconds": 400.0} for g in ("aa", "bb", "cc")]
    stages += [{"stage": "tokenized", "lang": "aa", "count": 100, "seconds": 400.0},
               {"stage": "tokenized", "lang": "bb", "count": 90, "seconds": 360.0},
               {"stage": "tokenized", "lang": "cc", "drop": "no_valid_cut", "count": 100}]
    jsonl(d / "stages.jsonl", stages)
    keys = [f"{g}_{i}" for g in ("aa", "bb") for i in range(20)]
    (d / "attempted.json").write_text(json.dumps({k: k[:2] for k in keys}))
    a = {k: i % 5 == 0 for i, k in enumerate(keys)}
    b = {k: v for k, v in a.items() if k not in ("aa_0", "bb_0")}       # two failed items lost their output
    (d / "run_a.json").write_text(json.dumps(a))
    (d / "run_b.json").write_text(json.dumps(b))
    jsonl(d / "fit.jsonl", [{"key": f"f{i}", "text": f"Sentence number {i}.", "clip": f"clips/f{i}.wav"}
                            for i in range(10)])
    jsonl(d / "final.jsonl", [{"key": f"t{i}", "text": f"Sentence number {i + 9}!", "clip": f"clips/t{i}.wav"}
                              for i in range(10)])                    # "sentence number 9" is in both
    items = []
    for i in range(30):
        end = 2.0 + 0.2 * i
        n = int(end * 12.5)
        capped = i % 6 == 0
        lg = [-6.0] * (n + 40) if capped else [-6.0] * (n + 2) + [0.5]
        items.append({"key": f"m{i}", "lang": "aa" if i % 2 else "bb", "logits": lg, "speech_end": end,
                      "capped": capped})
    items.append({"key": "m_empty", "lang": "aa", "logits": [], "speech_end": None, "capped": False})
    jsonl(d / "margin.jsonl", items)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic", float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
