"""Pure parts of the optional ZIPA runner (no model, no onnxruntime)."""
import importlib.util
from pathlib import Path

import numpy as np

from stit import recognition as R

spec = importlib.util.spec_from_file_location(
    "zipa_onnx_runner", Path(__file__).parents[1] / "examples/runners/zipa_onnx_runner.py")
Z = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Z)


def test_modifiers_attach_to_the_previous_phone_and_nothing_else_is_merged():
    pieces = ["t", "ʰ", "a", "ː", "t", "ʃ", "k", "ʷ", "n", "̃"]
    spans = [[i, i] for i in range(len(pieces))]
    phones, out = Z.join_pieces(pieces, spans)
    assert phones == ["tʰ", "aː", "t", "ʃ", "kʷ", "ñ"]          # t + ʃ without a tie bar stay two phones
    assert out[0] == [0, 1] and out[-1] == [8, 9]


def test_a_tie_bar_joins_the_next_piece():
    phones, _ = Z.join_pieces(["t", "͡", "s", "a"], [[0, 0], [1, 1], [2, 2], [3, 3]])
    assert phones == ["t͡s", "a"]


def test_greedy_collapses_repeats_drops_blank_and_special_pieces():
    tokens = {0: "<blk>", 1: "<sos/eos>", 2: "<unk>", 3: "▁", 4: "a", 5: "b"}
    ids = [0, 4, 4, 0, 4, 3, 5, 5, 1, 0]
    logits = np.full((len(ids), 6), -9.0)
    for t, i in enumerate(ids):
        logits[t, i] = -0.1
    pieces, spans, vals = Z.greedy(logits, tokens)
    assert pieces == ["a", "a", "b"] and spans == [[1, 2], [4, 4], [6, 7]] and len(vals[0]) == 2


def test_record_shape_is_a_valid_recognition_record():
    rec = {"schema": Z.SCHEMA, "item": "x", "system": "real", "recogniser": {"name": "zipa", "version": "onnx"},
           "status": "MEASURED", "reason": "", "phones": ["a"], "times": [[0.0, 0.04]], "confidence": [0.9]}
    assert R.validate(rec) == []
