#!/usr/bin/env python3
"""Phone recogniser runner: audio -> ``stit.recognition/0`` records (research example, not part of the package).

A wav2vec2 CTC phone model (for example an espeak-vocabulary XLSR fine-tune) transcribes each file greedily. Every
emitted phone carries its CTC frame span in seconds (frames of 20 ms at 16 kHz) and the mean posterior of its frames
as a confidence. Nothing is normalised here: the record keeps the recogniser's own tokens; ``stit.recognition``
compares them with the expected IPA and keeps both sides separate.

Inputs: a generation manifest (``stit.generation/0``: item, system, seed, audio) or any JSONL with an audio path
(``--audio-field``, ``--item-field``, ``--system``). ``--prompts`` also transcribes each distinct ``voice_prompt``
(records with system "prompt", item = the path as written), which the prompt-leak measure needs.
``--vocab-out`` writes the recogniser's output inventory: a phone that is not in it can never be emitted, so any
gate about it is UNSUPPORTED for this recogniser (``stit.recognition.unemittable``).

Resumable: records already in ``--out`` (same item and system) are skipped. CPU by default; needs torch,
transformers and scipy (none of them is a stit dependency). The recogniser is a measuring instrument: calibrate it
per language on real speech (``stit calibrate-recognition``) before using its output for a decision.

usage: phone_recognizer_runner.py --manifest GEN.jsonl --model-dir DIR --out REC.jsonl [--prompts] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_file(model_dir: Path) -> Path | None:
    for n in ("model.safetensors", "pytorch_model.bin"):
        p = model_dir / n
        if p.exists():
            return p
    return None


class Recogniser:
    def __init__(self, model_dir: Path, device: str = "cpu", threads: int = 4):
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        torch.set_grad_enabled(False)
        torch.set_num_threads(threads)
        self.torch, self.device = torch, device
        self.fx = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device).eval()
        self.vocab = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.id2tok = {int(v): k for k, v in self.vocab.items()}
        self.blank = int(self.vocab.get("<pad>", 0))

    def logits(self, path: str):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            x = resample_poly(x, 16000, sr).astype("float32")
        if x.size < 400:
            return None
        inp = self.fx(x, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        out = self.model(inp, output_hidden_states=False)
        return np.asarray(out.logits[0].float().cpu().numpy())

    def transcribe(self, path: str) -> dict:
        import numpy as np
        lg = self.logits(path)
        if lg is None:
            return {"status": "ABSTAINED", "reason": "shorter than 25 ms", "phones": None}
        z = lg - lg.max(1, keepdims=True)
        post = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        ids = lg.argmax(1)
        phones, times, conf = [], [], []
        t = 0
        while t < len(ids):
            i = int(ids[t])
            u = t
            while u + 1 < len(ids) and int(ids[u + 1]) == i:
                u += 1
            tok = self.id2tok.get(i, "")
            if i != self.blank and not tok.startswith("<") and tok != "|":
                phones.append(tok)
                times.append([round(t * 0.02, 3), round((u + 1) * 0.02, 3)])
                conf.append(round(float(post[t:u + 1, i].mean()), 4))
            t = u + 1
        return {"status": "MEASURED", "reason": "", "phones": phones, "times": times, "confidence": conf}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", help="recogniser name (default: the model directory's model name)")
    ap.add_argument("--weights-sha256", help="skip hashing the weights file")
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--item-field", default=None, help="default: the stit.genaudio key (item#s<seed>)")
    ap.add_argument("--system", help="system name for every record (default: the row's system)")
    ap.add_argument("--root", help="relative audio paths resolve here (default: the manifest's directory)")
    ap.add_argument("--prompts", action="store_true", help="also transcribe each distinct voice_prompt")
    ap.add_argument("--only-prompts", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vocab-out", type=Path, help="write the output inventory (one token per line) and exit")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from stit.recognition import SCHEMA, validate
    if a.vocab_out:
        v = json.loads((a.model_dir / "vocab.json").read_text(encoding="utf-8"))
        a.vocab_out.write_text("".join(f"{k}\n" for k in sorted(v) if not k.startswith("<")), encoding="utf-8")
        print(json.dumps({"tokens": len(v), "vocab_out": str(a.vocab_out)}))
        return 0
    wf = weights_file(a.model_dir)
    name = a.name or next((p for p in a.model_dir.parts if p.startswith("models--")), a.model_dir.name)
    name = name.replace("models--", "").replace("--", "/")
    ident = {"name": name, "version": a.model_dir.name[:12], "decoder": "ctc-greedy",
             "weights_sha256": a.weights_sha256 or (sha256_file(wf) if wf else None)}
    base = Path(a.root).resolve() if a.root else Path(a.manifest).resolve().parent
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()]
    if a.limit:
        rows = rows[: a.limit]
    jobs, seen_p = [], set()
    for r in rows:
        if not a.only_prompts:
            item = str(r[a.item_field]) if a.item_field else (
                f"{r['item']}#s{r['seed']}" if r.get("seed") is not None else str(r["item"]))
            jobs.append((item, a.system or r.get("system", "real"), r[a.audio_field]))
        vp = r.get("voice_prompt")
        if (a.prompts or a.only_prompts) and vp and vp not in seen_p:
            seen_p.add(vp)
            jobs.append((vp, "prompt", vp))
    done = set()
    if a.out.exists():
        for x in a.out.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(x)
                done.add((d["item"], d["system"]))
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    rec = Recogniser(a.model_dir, a.device, a.threads) if todo else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for n, (item, system, p) in enumerate(todo):
            path = p if os.path.isabs(p) else str(base / p)
            try:
                res = rec.transcribe(path) if os.path.exists(path) else {"status": "ERROR",
                                                                         "reason": "audio missing", "phones": None}
            except Exception as e:                       # noqa: BLE001 (one file, reported)
                res = {"status": "ERROR", "reason": f"{type(e).__name__}: {str(e)[:160]}", "phones": None}
            r = {"schema": SCHEMA, "item": item, "system": system, "recogniser": ident, "audio_sha256": None,
                 "times": None, "confidence": None, **res}
            pr = validate(r)
            if pr:
                raise ValueError(f"{item}: {pr}")
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    print(json.dumps({"jobs": len(jobs), "skipped_done": len(jobs) - len(todo), "written": len(todo),
                      "recogniser": ident}))
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
