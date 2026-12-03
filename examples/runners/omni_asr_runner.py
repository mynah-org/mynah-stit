#!/usr/bin/env python3
"""Orthographic ASR runner for an Omnilingual-ASR-style CTC model -> ``stit.asr/0`` (research example, not in the
package).

This is the ORTHOGRAPHIC evaluator family (text transcripts, compared with requested text: WER / CER, missing or
repeated endings, prompt leakage). It is kept apart from the acoustic phone recogniser (``stit.recognition/0``):
an ASR transcript passed through a G2P is never an observation of the acoustic realisation.

The model and its inference code are NOT part of stit. ``--code-dir`` is put on ``sys.path`` and ``--module`` (default
``hybrid.asr.omni``) must provide ``torch_model.load_model(weights, precision)`` returning a CTC model
``model(audio[B, T], lengths=[...]) -> logits[B, frames, vocab]`` with 20 ms frames, and ``torch_asr.normalize``
(utterance-level zero mean / unit variance, required by the model). ``--tokens`` is the piece table ("piece id" per
line; id 0 is the CTC blank, the piece " " is the word boundary).

Per file: greedy CTC text, words with frame times (start of the first, end of the last frame of their pieces) and a
confidence (mean posterior of the emitted frames); ``mean_confidence`` over the utterance. Times come from greedy CTC
spikes: they place a word, they do not segment it precisely (calibrate before using them for timing).

Identity: name, size, ``weights_sha256`` + ``weights_bytes`` and ``tokens_sha256`` (path-independent), precision,
decoder. Caching: ``--cache`` JSONL keyed by sha256(audio sha256, identity, config); a file seen before is never run
again, under any path. Resumable: items already in ``--out`` are skipped. Batching: ``--batch-size`` files per forward
(padded). CPU by default, ``--device cuda`` optional.

usage: omni_asr_runner.py --manifest M.jsonl --weights W.safetensors --tokens T.txt --code-dir DIR --name omni-ctc-1b
       --out ASR.jsonl [--cache C.jsonl] [--audio-field audio] [--item-field item] [--system S] [--prompts]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

SCHEMA = "stit.asr/0"


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def frames_for(n: int) -> int:
    """Valid output frames of the convolutional frontend for n input samples (strides 5, 2 x 6)."""
    for k, st in zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)):
        n = (n - k) // st + 1
    return max(0, n)


def decode(logits, tok: dict, blank: int = 0, hop: float = 0.02) -> dict:
    """Greedy CTC with word times and confidences (pure numpy)."""
    import numpy as np
    z = logits - logits.max(1, keepdims=True)
    post = np.exp(z)
    post /= post.sum(1, keepdims=True)
    ids = logits.argmax(1)
    pieces, t = [], 0
    while t < len(ids):
        k = int(ids[t])
        u = t
        while u + 1 < len(ids) and int(ids[u + 1]) == k:
            u += 1
        if k != blank:
            pieces.append((tok.get(k, ""), t, u, float(post[t:u + 1, k].mean())))
        t = u + 1
    words, cur = [], []
    for p in pieces + [(" ", None, None, None)]:
        if p[0].isspace() or p[0] == "▁":
            if cur:
                words.append({"w": "".join(x[0] for x in cur), "t0": round(cur[0][1] * hop, 3),
                              "t1": round((cur[-1][2] + 1) * hop, 3),
                              "conf": round(sum(x[3] for x in cur) / len(cur), 4)})
                cur = []
        else:
            cur.append(p)
    text = " ".join(w["w"] for w in words)
    confs = [p[3] for p in pieces if not p[0].isspace()]
    return {"text": text, "words": words, "mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
            "frames": int(len(ids))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights", default=os.environ.get("STIT_OMNI_WEIGHTS"))
    ap.add_argument("--tokens", default=os.environ.get("STIT_OMNI_TOKENS"))
    ap.add_argument("--code-dir", default=os.environ.get("STIT_OMNI_CODE"))
    ap.add_argument("--module", default="hybrid.asr.omni")
    ap.add_argument("--name", required=True, help="evaluator name, e.g. omni-ctc-v2-1b")
    ap.add_argument("--weights-sha256", help="skip hashing the weights (must be the real sha256)")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--audio-field", default="audio")
    ap.add_argument("--item-field", default=None, help="default: stit.genaudio key (item#s<seed>)")
    ap.add_argument("--system", default=None)
    ap.add_argument("--root", help="relative audio paths resolve here (default: the manifest's directory)")
    ap.add_argument("--prompts", action="store_true", help="also transcribe each distinct voice_prompt (system prompt)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=40.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if not (a.weights and a.tokens and a.code_dir):
        ap.error("--weights, --tokens and --code-dir (or STIT_OMNI_WEIGHTS / _TOKENS / _CODE) are required")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    sys.path.insert(0, a.code_dir)
    import numpy as np
    import soundfile as sf
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    tm = importlib.import_module(f"{a.module}.torch_model")
    ta = importlib.import_module(f"{a.module}.torch_asr")
    tok = {}
    for line in Path(a.tokens).read_text(encoding="utf-8").splitlines():
        if line.strip():
            t, i = line.rsplit(" ", 1)
            tok[int(i)] = t
    ident = {"name": a.name, "version": "ctc-v2", "weights_sha256": a.weights_sha256 or sha256_file(a.weights),
             "weights_bytes": os.path.getsize(a.weights), "tokens_sha256": sha256_file(a.tokens),
             "precision": a.precision,
             "decoder": "ctc-greedy", "text": "raw model output"}
    cfg = {"max_seconds": a.max_seconds, "normalize": "utterance zero-mean unit-variance"}
    id_key = hashlib.sha256(json.dumps([ident, cfg], sort_keys=True).encode()).hexdigest()
    base = Path(a.root).resolve() if a.root else Path(a.manifest).resolve().parent
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8") if x.strip()][: a.limit]
    jobs, seen = [], set()
    for r in rows:
        item = str(r[a.item_field]) if a.item_field else (
            f"{r['item']}#s{r['seed']}" if r.get("seed") is not None else str(r["item"]))
        jobs.append((item, a.system or r.get("system", "real"), r[a.audio_field]))
        vp = r.get("voice_prompt")
        if a.prompts and vp and vp not in seen:
            seen.add(vp)
            jobs.append((vp, "prompt", vp))
    done = set()
    if a.out.exists():
        for x in a.out.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(x)
                done.add((d["item"], d["system"]))
            except (json.JSONDecodeError, KeyError):
                pass
    cache = {}
    if a.cache and a.cache.exists():
        for x in a.cache.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(x)
                cache[d["key"]] = d["result"]
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    model = None
    t_start, n_model, audio_s = time.time(), 0, 0.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "a", encoding="utf-8")
    fc = open(a.cache, "a", encoding="utf-8") if a.cache else None

    def emit(item, system, res, sha):
        r = {"schema": SCHEMA, "item": item, "system": system, "asr": ident, "audio_sha256": sha, **res}
        fo.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        fo.flush()

    pending = []
    load_s = [0.0]

    def flush_batch():
        nonlocal model, n_model, audio_s
        if not pending:
            return
        if model is None:
            t_load = time.time()
            model = tm.load_model(a.weights, precision=a.precision).to(torch.device(a.device))
            if hasattr(model, "move_quant"):
                model.move_quant(torch.device(a.device))
            model.eval()
            load_s[0] = time.time() - t_load
        xs = [ta.normalize(x) for _, _, _, x, _ in pending]
        n = max(len(x) for x in xs)
        pad = np.zeros((len(xs), n), np.float32)
        for i, x in enumerate(xs):
            pad[i, :len(x)] = x
        with torch.inference_mode():
            lg = model(torch.from_numpy(pad).to(torch.device(a.device)), lengths=[len(x) for x in xs])
            lg = lg.float().cpu().numpy()
        for i, (item, system, sha, x, key) in enumerate(pending):
            res = {"status": "MEASURED", "reason": "", **decode(lg[i, :frames_for(len(x))], tok)}
            n_model += 1
            audio_s += len(x) / 16000
            if fc:
                fc.write(json.dumps({"key": key, "result": res}, ensure_ascii=False) + "\n")
                fc.flush()
            cache[key] = res
            emit(item, system, res, sha)
        pending.clear()

    for item, system, p in todo:
        path = p if os.path.isabs(p) else str(base / p)
        if not os.path.exists(path):
            emit(item, system, {"status": "ERROR", "reason": "audio missing", "text": None, "words": None}, None)
            continue
        sha = sha256_file(path)
        key = hashlib.sha256(f"{sha}|{id_key}".encode()).hexdigest()
        if key in cache:
            emit(item, system, cache[key], sha)
            continue
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / sr)), np.arange(len(x)), x).astype(
                np.float32)
        x = x[: int(a.max_seconds * 16000)]
        if len(x) < 400:
            emit(item, system, {"status": "ABSTAINED", "reason": "shorter than 25 ms", "text": None, "words": None},
                 sha)
            continue
        pending.append((item, system, sha, x, key))
        if len(pending) >= a.batch_size:
            flush_batch()
    flush_batch()
    el = time.time() - t_start - load_s[0]
    print(json.dumps({"jobs": len(jobs), "skipped_done": len(jobs) - len(todo), "model_runs": n_model,
                      "elapsed_s": round(el, 1), "model_load_s": round(load_s[0], 1),
                      "items_per_s": round(n_model / el, 3) if n_model and el else None,
                      "audio_s_per_s": round(audio_s / el, 3) if n_model and el else None, "asr": ident}))
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
