"""Synthetic fixtures: sine-tone "speech" islands in digital silence, written to a temp dir (no real audio)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

SR = 16000


def tone_wav(path, seconds: float, islands: list, sr: int = SR, amp: float = 0.3, noise_db: float = -90.0):
    """Write a mono WAV of ``seconds`` with a 220 Hz tone inside each (start, end) island and faint noise elsewhere."""
    n = int(seconds * sr)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n).astype(np.float32) * (10 ** (noise_db / 20))
    t = np.arange(n) / sr
    for a, b in islands:
        m = (t >= a) & (t < b)
        x[m] += (amp * np.sin(2 * np.pi * 220 * t[m])).astype(np.float32)
    sf.write(str(path), x, sr)
    return str(path)


def words_for(islands: list, names=None, shift_end: float = 0.0) -> list:
    """One aligned word per island; ``shift_end`` moves the LAST word's end (a late or early aligner)."""
    w = [{"word": (names[i] if names else f"w{i}"), "start": round(a, 3), "end": round(b, 3)}
         for i, (a, b) in enumerate(islands)]
    if w and shift_end:
        w[-1]["end"] = round(w[-1]["end"] + shift_end, 3)
    return w


def write_manifest(path, rows: list) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(path)


@pytest.fixture
def data(tmp_path):
    """A small two-language dataset: 'aa' clean, 'bb' with a late last-word alignment and long trailing silence."""
    d = tmp_path / "data"
    d.mkdir()
    rows = []
    isl = [(0.3, 1.2), (1.5, 2.6), (2.9, 4.0)]
    for i in range(6):
        p = tone_wav(d / f"aa_{i}.wav", 4.3, isl)
        rows.append({"path": p, "duration": 4.3, "transcript": "w0 w1 w2", "words": words_for(isl), "lang": "aa",
                     "corpus": "books"})
    for i in range(6):
        p = tone_wav(d / f"bb_{i}.wav", 6.0, isl)          # 2 s of silence after the speech
        rows.append({"path": p, "duration": 6.0, "transcript": "w0 w1 w2", "words": words_for(isl, shift_end=0.5),
                     "lang": "bb", "corpus": "clips"})
    return tmp_path, rows
