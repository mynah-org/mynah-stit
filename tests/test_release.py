"""Latents integrity, lock / verify, export-worst, the EOS correction proposal and byte-identical reports."""
import json
import struct

import numpy as np
import pytest
from conftest import tone_wav, write_manifest

from stit import latents
from stit.cache import Cache
from stit.cli import main
from stit.profiles.pocket_eos_fix import decide, end_class, last_spoken, propose


def write_safetensors(path, shape, dtype="F32", key="latents", truncate=0):
    n = int(np.prod(shape)) * 4
    h = json.dumps({key: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, n]}}).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * (n - truncate))
    return str(path)


# --- latents -------------------------------------------------------------------------------------------------------
def test_latents_header_and_frames(tmp_path):
    ok = write_safetensors(tmp_path / "a.safetensors", (54, 32))          # 4.3 s x 12.5 = 53.75
    r = latents.check(ok, 4.3, 12.5)
    assert r["frames"] == 54 and "problem" not in r
    assert latents.check(write_safetensors(tmp_path / "b.safetensors", (75, 32)), 4.3, 12.5)["problem"] == \
        "frame_mismatch"
    assert latents.check(write_safetensors(tmp_path / "c.safetensors", (54, 32), truncate=8), 4.3, 12.5)[
        "problem"] == "truncated"
    assert latents.check(write_safetensors(tmp_path / "d.safetensors", (54, 32), key="x"), 4.3, 12.5)["problem"] == \
        "key_missing"
    (tmp_path / "e.safetensors").write_bytes(b"placeholder")
    assert latents.check(str(tmp_path / "e.safetensors"), 4.3, 12.5)["problem"] == "unreadable"
    assert latents.check(str(tmp_path / "nope.safetensors"), 4.3, 12.5)["problem"] == "missing"


def test_latents_findings_in_validate(data, tmp_path):
    root, rows = data
    (tmp_path / "lat").mkdir()
    rows = [dict(r) for r in rows[:6]]
    rows[0]["latents_file"] = write_safetensors(tmp_path / "lat" / "0.safetensors", (54, 32))
    rows[1]["latents_file"] = write_safetensors(tmp_path / "lat" / "1.safetensors", (20, 32))   # wrong utterance
    rows[2]["latents_file"] = str(tmp_path / "lat" / "2.safetensors")
    (tmp_path / "lat" / "2.safetensors").write_bytes(b"\xff" * 4)                               # unreadable
    m = write_manifest(tmp_path / "lat.jsonl", rows)
    out = tmp_path / "v.json"
    assert main(["validate", m, "--out", str(out), "--quiet"]) == 1
    rep = json.loads(out.read_text())
    checks = {f["check"] for f in rep["findings"] if f["level"] == "FAIL"}
    assert {"integrity.latents_frames", "integrity.latents_unreadable"} <= checks
    assert rep["integrity_counts"]["latents_checked"] == 3 and rep["integrity_counts"]["latents_bad"] == 2


# --- EOS target correction proposal: the source tool's fixtures (explicit v1 parameters) ---------------------------
def test_eos_fix_decide_late_end_is_corrected():
    db = [-10.0] * 150 + [-80.0] * 150          # speech to 1.5 s, silence after; last word aligned 1.0-2.6 s
    r = decide(db, 1.0, 2.6, 3.0, 45, 0.15, 0.2, 30)
    assert r["modify"] and r["est"] == 1.5 and r["new_end"] == 1.65 and abs(r["shift"] - 0.95) < 1e-9


def test_eos_fix_decide_keeps_good_and_weak_endings():
    db = [-10.0] * 150 + [-80.0] * 150
    assert not decide(db, 1.0, 1.7, 3.0, 45, 0.15, 0.2, 30)["modify"]          # shift < 0.2 s: aligned_end_ok
    weak = [-10.0] * 150 + [-38.0] * 40 + [-80.0] * 110                        # a weak fricative tail to 1.9 s
    r = decide(weak, 1.0, 2.6, 3.0, 45, 0.15, 0.2, 30)
    assert r["est"] == 1.9 and r["new_end"] == 2.05 and r["modify"]           # the tail is kept (+0.15 s)
    quiet_rel_row = [-10.0] * 100 + [-50.0] * 60 + [-75.0] * 140              # last word itself 35-50 dB down
    r2 = decide(quiet_rel_row, 1.0, 2.6, 3.0, 45, 0.15, 0.2, 30)
    assert r2["reason"] in ("no_speech_found", "removed_part_not_quiet")      # never cut a quiet last word
    assert not r2["modify"]


def test_eos_fix_v2_defaults_supersede_v1():
    from stit.profiles.pocket_eos_fix import PARAMS, PARAMS_V1_SUPERSEDED
    assert PARAMS == {"floor_db": 50.0, "safety": 0.25, "min_shift": 0.2, "word_margin_db": 30.0}
    assert PARAMS_V1_SUPERSEDED["floor_db"] == 45.0 and PARAMS_V1_SUPERSEDED["safety"] == 0.15
    db = [-10.0] * 150 + [-80.0] * 150
    r = decide(db, 1.0, 2.6, 3.0)                                              # defaults = v2
    assert r["modify"] and r["est"] == 1.5 and r["new_end"] == 1.75 and abs(r["shift"] - 0.85) < 1e-9
    assert not decide(db, 1.0, 1.9, 3.0)["modify"]                             # 1.9 - 1.75 < 0.2: aligned_end_ok
    weak = [-10.0] * 150 + [-47.0] * 40 + [-80.0] * 110                        # tail 37 dB below the row peak...
    assert decide(weak, 1.0, 2.6, 3.0, 45, 0.15)["est"] == 1.5                 # ...v1 (45 dB) misses it
    r = decide(weak, 1.0, 2.6, 3.0)
    assert r["est"] == 1.9 and r["new_end"] == 2.15 and r["modify"]           # v2 (50 dB) keeps it, + 0.25 s


def test_eos_fix_helpers():
    assert end_class("kʰ") == "aspirated" and end_class("ɡas") == "fricative" and end_class("tak") == "stop"
    assert end_class("mama") == "other"
    i, w = last_spoken([{"word": "a", "start": 0, "end": 1}, {"word": "»", "start": None, "end": None}])
    assert i == 0 and w["word"] == "a"
    assert last_spoken([{"word": "a", "start": 0, "end": 1}, {"word": "1943", "start": None, "end": None}]) == \
        (None, None)


def test_eos_fix_proposal_end_to_end_is_read_only(data, tmp_path):
    root, rows = data
    rows = [dict(r) for r in rows]
    rows[0]["words"] = rows[0]["words"][:-1] + [{"word": "1943", "start": None, "end": None}]
    m = write_manifest(tmp_path / "m.jsonl", rows + rows[:2])                  # repeats: first occurrence only
    before = (tmp_path / "m.jsonl").read_bytes()
    rep = propose(m)
    assert rep["unique_rows"] == 12 and (tmp_path / "m.jsonl").read_bytes() == before
    s = rep["summary"]
    assert s["aa"]["last_word_unaligned"] == 1 and s["aa"].get("late_aligned_end", 0) == 0
    assert s["bb"]["late_aligned_end"] == 6                                     # +0.5 s late aligner, silence after
    r = next(v for v in rep["rows"].values() if v["lang"] == "bb")
    assert r["modify"] and abs(r["shift"] - 0.25) < 0.02                         # 4.5 -> est 4.0 + 0.25 (v2)
    assert rep["params"]["params_version"] == "eos_fix/2"
    assert main(["eos-fix", m, "--out", m, "--quiet"]) == 3                      # never writes over the manifest


# --- lock / verify -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["none", "stat", "sha256"])
def test_lock_verify_round_trip(data, tmp_path, mode):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    lk = tmp_path / f"lock_{mode}.json"
    assert main(["lock", m, "--assets", mode, "--out", str(lk), "--quiet"]) == 0
    first = lk.read_bytes()
    assert main(["lock", m, "--assets", mode, "--out", str(lk), "--quiet"]) == 3           # no silent overwrite
    assert main(["lock", m, "--assets", mode, "--out", str(lk), "--force", "--quiet"]) == 0
    assert lk.read_bytes() == first                                                          # deterministic
    assert main(["verify", str(lk), "--quiet"]) == 0
    if mode != "none":
        tone_wav(rows[1]["path"], 4.3, [(0.3, 1.2)], amp=0.2)          # same size, new content
        code = main(["verify", str(lk), "--quiet", "--out", str(tmp_path / "v.json")])
        assert code == (1 if mode == "sha256" else 0)
    with open(m, "a", encoding="utf-8") as f:
        f.write(json.dumps(rows[0]) + "\n")
    assert main(["verify", str(lk), "--quiet", "--out", str(tmp_path / "v2.json")]) == 1
    v = json.loads((tmp_path / "v2.json").read_text())
    assert any(f["check"] == "lock.manifest_changed" for f in v["findings"])


# --- export-worst --------------------------------------------------------------------------------------------------
def test_export_worst_json_and_clips(data, tmp_path):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    prop = tmp_path / "prop.json"
    assert main(["eos-fix", m, "--out", str(prop), "--quiet"]) == 0
    od = tmp_path / "listen"
    assert main(["export-worst", m, "--out-dir", str(od), "--n", "2", "--proposal", str(prop), "--clips",
                 "--quiet"]) == 0
    w = json.loads((od / "worst.json").read_text())["worst"]
    assert set(w) == {"trail_kept", "late_end_bias", "eos_fix_shift"}
    top = w["trail_kept"]["bb"][0]
    assert len(w["trail_kept"]["bb"]) == 2 and top["value"] > w["trail_kept"]["aa"][0]["value"]
    assert top["window"][0] < top["speech_end_est"] < top["target_end"] <= top["window"][1]
    assert (od / top["clip"]).exists() and len(w["eos_fix_shift"]["bb"]) == 2
    assert main(["export-worst", m, "--out-dir", str(od), "--quiet"]) == 3     # never overwrites an export


# --- reproducibility -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cmd", [["validate"], ["profile"], ["eos-fix"]])
def test_two_runs_give_byte_identical_json(data, tmp_path, cmd):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    outs = []
    cache = [] if cmd == ["eos-fix"] else ["--cache", str(tmp_path / "c.json")]
    for i, extra in enumerate((["--workers", "1"], ["--workers", "2"] + cache)):
        o = tmp_path / f"r{i}.json"
        main(cmd + [m, "--out", str(o), "--quiet"] + extra)
        outs.append(o.read_bytes())
    assert outs[0] == outs[1]
    rep = json.loads(outs[0])
    h = rep["header"]
    assert h["tool_version"] and h["inputs"][0]["sha256"] and "seconds" not in rep and "cache" not in rep
    assert list(rep) == sorted(rep)
    if cmd == ["validate"]:
        assert h["params"]["seed"] == 0 and h["profile"] == "pocket_tts_phonemic" and h["profile_version"]


def test_cache_ignores_other_schema_and_invalidates_on_change(data, tmp_path):
    root, rows = data
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"some": "old flat cache"}))
    assert Cache(str(c)).data == {}
    m = write_manifest(tmp_path / "m.jsonl", rows[:2])
    from stit.profile import run
    run(m, cache=str(c))
    assert run(m, cache=str(c))["cache"]["hits"] == 2
    tone_wav(rows[0]["path"], 4.5, [(0.3, 1.2)])                                  # rewritten file: new size
    assert run(m, cache=str(c))["cache"]["misses"] == 1


def test_formats_and_actionable_messages(data, tmp_path, capsys):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    assert main(["validate", m, "--format", "md"]) == 2
    out = capsys.readouterr().out
    assert "| lang |" in out and "**VERDICT: HOLD**" in out and "Next step:" in out and "fix:" in out
    assert main(["validate", m, "--format", "json"]) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "HOLD"


def test_usage_errors_exit_3_not_2(capsys):
    assert main(["validate"]) == 3            # 2 is reserved for HOLD
    assert main(["nope"]) == 3


def test_eos_fix_help_states_risk_is_not_repair(capsys):
    with pytest.raises(SystemExit):
        main(["eos-fix", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "NOT a model repair" in out and "MEASURED" in out


# --- tokenizer coverage --------------------------------------------------------------------------------------------
def _tok(tmp_path, vocab, byte_fallback=True, typ="BPE", pre=None):
    d = {"model": {"type": typ, "vocab": vocab, "byte_fallback": byte_fallback}, "added_tokens": [],
         "pre_tokenizer": pre}
    p = tmp_path / "tokenizer.json"
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return str(p)


def test_tokenizer_coverage_levels(tmp_path):
    from stit.tokenizer import check, load
    rows = [("xx", i, "pa tɛ kʊ") for i in range(50)] + [("xx", 99, "ɓa")] + [("yy", 0, "pa")]
    tok = load(_tok(tmp_path, {"p": 0, "a": 1, "▁t": 2, "ɛ": 3, "k": 4}))      # ʊ and ɓ missing
    summ, fs = check(rows + rows, tok)                                           # repeats counted once
    assert summ["xx"]["uncovered_chars"] == {"ʊ": 50, "ɓ": 1} and summ["yy"]["uncovered_chars"] == {}
    assert [(f.check, f.level, f.group) for f in fs] == [("tokenizer.byte_fallback_chars", "HOLD", "xx")]
    rare = [("zz", i, "pa") for i in range(199)] + [("zz", 199, "ɓa")]          # ɓ in 0.5 % of utterances
    assert check(rare, tok)[1][0].level == "WARNING"
    nofb = load(_tok(tmp_path, {"p": 0, "a": 1}, byte_fallback=False))
    assert check([("yy", 0, "pə")], nofb)[1][0].level == "FAIL"
    uni = load(_tok(tmp_path, [["▁p", 0.0], ["a", -1.0]], typ="Unigram"))
    assert check([("yy", 0, "pa")], uni)[1] == []
    bl = load(_tok(tmp_path, {"a": 0}, pre={"type": "Sequence", "pretokenizers": [{"type": "ByteLevel"}]}))
    assert check([("yy", 0, "ʊ")], bl)[1][0].level == "NOT_MEASURED"


def test_phonemes_cli_with_tokenizer(data, tmp_path):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    t = _tok(tmp_path, {"w": 0, "0": 1, "1": 2, "2": 3})
    out = tmp_path / "ph.json"
    assert main(["phonemes", m, "--tokenizer", t, "--out", str(out), "--quiet"]) in (0, 2)
    rep = json.loads(out.read_text())
    assert rep["tokenizer"]["pieces"] == 4 and any(i["path"] == t for i in rep["header"]["inputs"])


# --- recurrence of failed items, EMA inertia -----------------------------------------------------------------------
def test_overlap_pair_and_suite():
    from stit.recurrence import hard_case_suite, hypergeom_upper, overlap, pair
    a = {f"i{k}": k < 10 for k in range(100)}
    b = {f"i{k}": k < 5 or 50 <= k < 55 for k in range(100)}
    p = pair(a, b)
    assert (p["both"], p["failed_a"], p["failed_b"], p["shared_items"]) == (5, 10, 10, 100)
    assert p["jaccard"] == round(5 / 15, 3) and p["expected_both"] == 1.0 and p["observed_over_chance"] == 5.0
    assert p["p_upper"] < 0.01 and hypergeom_upper(100, 10, 10, 0) == 1.0
    c = {k: v for k, v in list(a.items())[:50]}                     # partial run: compared on shared items only
    assert pair(a, c)["shared_items"] == 50
    s = hard_case_suite({"r1": a, "r2": b, "r3": c}, 2)
    assert s["suite_size"] == 10 and s["items"]["i0"] == {"failed": 3, "evaluated": 3}
    assert "i50" not in s["items"] and s["runs"] == ["r1", "r2", "r3"]
    assert len(overlap({"r1": a, "r2": b, "r3": c})["pairs"]) == 3


def test_overlap_cli_writes_suite(tmp_path):
    runs = []
    for r in range(4):
        d = {f"i{k}": (k < 8) or (k == 20 + r) for k in range(80)}
        runs.append(tmp_path / f"run{r}.json")
        runs[-1].write_text(json.dumps(d))
    suite = tmp_path / "hard.json"
    out = tmp_path / "ov.json"
    code = main(["gate", "--overlap", *map(str, runs), "--suite-min-failed", "3", "--suite-out", str(suite),
                 "--out", str(out), "--quiet"])
    assert code == 0
    rep = json.loads(out.read_text())
    assert len(rep["pairs"]) == 6 and rep["findings"][0]["level"] == "WARNING"
    s = json.loads(suite.read_text())
    assert s["suite_size"] == 8 and len(s["runs"]) == 4 and s["runs"][0]["sha256"] and s["k"] == 3
    (tmp_path / "bad.json").write_text(json.dumps({"x": 1}))
    assert main(["gate", "--overlap", str(runs[0]), str(tmp_path / "bad.json"), "--quiet"]) == 3
    assert main(["gate", "--quiet"]) == 3                                         # neither a gate nor an overlap


def test_ema_inertia_numbers_and_gate_warning(tmp_path, capsys):
    from stit.gate import evaluate
    from stit.recurrence import ema_table
    assert [r["parent_weight"] for r in ema_table(0.999, [250, 500, 1000])] == [0.779, 0.606, 0.368]
    spec = {"gates": [{"metric": "cap", "max": 0.5}]}
    r = evaluate(spec, {"cap": 0.1}, ema={"decay": 0.999, "steps": 500})
    assert r["verdict"] == "WARNING" and r["findings"][0]["check"] == "gate.ema_inertia"
    assert evaluate(spec, {"cap": 0.1}, ema={"decay": 0.999, "steps": 1000})["verdict"] == "PASS"
    assert evaluate(spec, {"cap": 0.1, "ema": {"decay": 0.999, "steps_since_parent": 250}})["verdict"] == "WARNING"
    assert evaluate(spec, {"cap": 0.9}, ema={"decay": 0.999, "steps": 250})["verdict"] == "FAIL"
    assert main(["ema-inertia", "--decay", "0.999", "--steps", "250,500,1000"]) == 0
    assert "0.606" in capsys.readouterr().out
