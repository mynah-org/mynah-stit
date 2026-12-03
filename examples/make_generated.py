#!/usr/bin/env python3
"""Write a synthetic generated-audio demo for `stit regress` (sine tones and silence, no real speech).

usage: python examples/make_generated.py OUT_DIR

OUT_DIR/gen.jsonl holds two systems on 40 matched items (seed 11): `base` (clean outputs) and `cand` (a quarter of
its outputs are empty, and its voice prompt is near-silent), plus OUT_DIR/rec.jsonl, a recognition file in the
`stit.recognition/0` format written as a recogniser would (phones only, no model involved)."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def tone(seconds, db, lead=0.1, trail=0.15, f=220.0):
    t = np.arange(int(seconds * SR)) / SR
    x = 10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * f * t)
    x = np.concatenate([np.zeros(int(lead * SR)), x, np.zeros(int(trail * SR))])
    return (x + 1e-4 * np.random.default_rng(1).standard_normal(len(x))).astype(np.float32)


def main(out: Path) -> None:
    (out / "wav").mkdir(parents=True, exist_ok=True)
    sf.write(out / "prompt_ok.wav", tone(4.0, -22), SR)
    sf.write(out / "prompt_quiet.wav", tone(4.0, -62), SR)
    words = ["kitabu", "maji", "nyumba", "chakula", "rafiki"]
    rows, recs = [], []
    rec = {"name": "demo-recogniser", "version": "0", "decoder": "none"}
    for i in range(40):
        w = words[i % len(words)]
        for system in ("base", "cand"):
            empty = system == "cand" and i % 4 == 0
            x = np.zeros(int(0.8 * SR), np.float32) if empty else tone(0.06 * len(w), -20)
            p = f"wav/{system}_{i}.wav"
            sf.write(out / p, x, SR)
            rows.append({"item": f"w{i}", "system": system, "seed": 11, "audio": p, "lang": "sw", "ipa": w,
                         "kind": "word", "condition": "isolated", "hit_cap": False,
                         "voice_prompt": "prompt_quiet.wav" if system == "cand" else "prompt_ok.wav"})
            recs.append({"schema": "stit.recognition/0", "item": f"w{i}#s11", "system": system, "recogniser": rec,
                         "status": "MEASURED", "reason": "", "phones": [] if empty else list(w)})
    (out / "gen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "rec.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    print(f"wrote {len(rows)} generations to {out}/gen.jsonl and {out}/rec.jsonl")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo_gen"))
