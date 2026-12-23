"""stit.receipt: a dataset construction that cannot be rebuilt is not evidence."""

import hashlib
import json

import pytest

from stit import receipt as R
from stit import select as S


def build(tmp, seed=1, body=b"row\n"):
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "source.jsonl"
    src.write_bytes(b'{"id": 1}\n{"id": 2}\n')
    out = tmp / "P1.jsonl"
    out.write_bytes(body * (seed + 1))
    tool = tmp / "builder.py"
    tool.write_text("# the builder\n")
    rec = R.make(
        tool={"name": "builder", "version": "1", "sha256": R.sha256(tool)},
        sources=[R.file_record(src)],
        config={"hours": [1.0], "cap_s": 150.0},
        seeds={"split": seed},
        ordering=["readers sorted by id, then shuffled with the split seed"],
        splits={"eval": ["a"], "train": ["b", "c"]},
        exclusions={"speakers": ["a"], "texts_sha256": "0" * 64},
        objective={"method": "greedy", "weights": "rare"},
        outputs=[R.file_record(out, root=tmp, rows=True)],
        licences=[{"source": "corpus", "licence": "CC BY 4.0"}],
        invocation=["builder.py", "source.jsonl", "--seed", str(seed)],
        selector=S,
    )
    R.write(tmp / "RECEIPT.json", rec)
    return rec, tmp


def test_a_receipt_names_code_inputs_settings_and_outputs_by_hash(tmp_path):
    rec, d = build(tmp_path)
    assert rec["schema"] == "stit.dataset-receipt/1"
    assert rec["outputs"] == [{"path": "P1.jsonl",
                               "sha256": hashlib.sha256(b"row\nrow\n").hexdigest(),
                               "bytes": 8, "rows": 2}]
    assert rec["toolkit"]["selector"] == {"name": "select", "version": S.VERSION, "schema": S.SCHEMA}
    assert len(rec["toolkit"]["implementation"]) == 64 and rec["toolkit"]["implementation"] == R.implementation()
    assert rec["invocation"]["argv"] == ["builder.py", "source.jsonl", "--seed", "1"]
    stored = json.loads((d / "RECEIPT.json").read_text())
    assert stored == rec and R.check(d / "RECEIPT.json") == {"status": "MATCH", "problems": [], "checked": 2}
    assert rec["sources"][0]["path"] == str(d / "source.jsonl")  # absolute as given: found where it is


def test_check_reports_a_changed_or_missing_file_and_never_skips(tmp_path):
    rec, d = build(tmp_path)
    (d / "P1.jsonl").write_bytes(b"row\nrow!")  # same size, one byte differs
    out = R.check(d / "RECEIPT.json")
    assert out["status"] == "MISMATCH" and out["problems"] == ["outputs: P1.jsonl differs from the receipt"]
    (d / "P1.jsonl").unlink()
    (d / "source.jsonl").write_bytes(b"changed corpus\n")
    out = R.check(d / "RECEIPT.json")
    assert out["status"] == "MISMATCH" and len(out["problems"]) == 2 and "missing" in out["problems"][0]


def test_two_builds_of_one_construction_are_the_same_and_any_difference_is_named(tmp_path):
    a, _ = build(tmp_path / "a")
    b, _ = build(tmp_path / "b")
    assert R.same_build(a, b) == []
    c, _ = build(tmp_path / "c", seed=2)
    assert R.same_build(a, c) == ["seeds", "outputs:P1.jsonl"]
    d = json.loads(json.dumps(a))
    d["toolkit"]["implementation"] = "f" * 64  # the toolkit's code changed, the outputs happen to agree
    assert R.same_build(a, d) == ["toolkit.implementation"]
    e = json.loads(json.dumps(a))
    e["tool"]["sha256"] = "e" * 64  # the builder script changed
    e["sources"][0]["sha256"] = "d" * 64
    assert R.same_build(a, e) == ["tool", "sources"]
    f = json.loads(json.dumps(a))
    f["outputs"].append({"path": "R1.jsonl", "sha256": "a" * 64, "bytes": 1})
    assert R.same_build(a, f) == ["outputs:R1.jsonl"]


def test_an_incomplete_receipt_is_refused(tmp_path):
    rec, _ = build(tmp_path)
    for key in R.REQUIRED:
        bad = {k: v for k, v in rec.items() if k != key}
        with pytest.raises(ValueError):
            R.validate(bad)
    for change in (
        {"outputs": []},
        {"sources": [{"path": "x"}]},
        {"config": {}},
        {"ordering": []},
        {"tool": {"name": "b"}},
        {"invocation": {"argv": []}},
        {"licences": [], "notes": ""},
        {"config": {"x": float("nan")}},
        {"schema": "other/1"},
        {"toolkit": {}},
        {"toolkit": None},
        {"splits": None},
        {"objective": {}},
        {"exclusions": []},
        {"licences": [{}]},
        {"licences": [{"source": "x"}]},
        {"invocation": {"argv": [1]}},
        {"ordering": [""]},
        {"outputs": [{"path": "/etc/hosts", "sha256": "a" * 64}]},
        {"outputs": [{"path": "../x", "sha256": "a" * 64}]},
        {"outputs": [{"path": "a/m.jsonl", "sha256": "a" * 64}, {"path": "a/m.jsonl", "sha256": "b" * 64}]},
        {"outputs": [{"path": "m.jsonl", "sha256": "a" * 64, "bytes": -1}]},
    ):
        with pytest.raises(ValueError):
            R.validate({**rec, **change})
    R.validate({**rec, "licences": [], "notes": "synthetic rows made for a test: no licence applies"})


def test_the_implementation_digest_changes_with_the_code(tmp_path, monkeypatch):
    before = R.implementation()
    pkg = tmp_path / "stit"
    pkg.mkdir()
    (pkg / "receipt.py").write_text("x = 1\n")
    monkeypatch.setattr(R, "__file__", str(pkg / "receipt.py"))
    one = R.implementation()
    (pkg / "select.py").write_text("y = 2\n")
    assert len({before, one, R.implementation()}) == 3


def test_outputs_are_compared_by_relative_path_and_sources_in_order(tmp_path):
    a, _ = build(tmp_path / "a")
    two = json.loads(json.dumps(a))
    two["outputs"] = [{"path": "train/m.jsonl", "sha256": "a" * 64}, {"path": "eval/m.jsonl", "sha256": "b" * 64}]
    swapped = json.loads(json.dumps(two))
    swapped["outputs"] = [{"path": "train/m.jsonl", "sha256": "b" * 64}, {"path": "eval/m.jsonl", "sha256": "a" * 64}]
    assert R.same_build(two, swapped) == ["outputs:eval/m.jsonl", "outputs:train/m.jsonl"]  # same file NAME, two files
    s2 = json.loads(json.dumps(a))
    s2["sources"] = [{"path": "x", "sha256": "1" * 64}, {"path": "y", "sha256": "2" * 64}]
    s3 = json.loads(json.dumps(s2))
    s3["sources"].reverse()
    assert R.same_build(s2, s3) == ["sources"]  # the roles of two inputs swapped
    py = json.loads(json.dumps(a))
    py["toolkit"]["python"] = "0.0.0"
    st = json.loads(json.dumps(a))
    st["status"] = "FAILED"
    assert R.same_build(a, py) == ["toolkit.python"] and R.same_build(a, st) == ["status"]


def test_check_finds_sources_under_a_root_only_when_they_are_relative_and_refuses_a_failed_build(tmp_path):
    rec, d = build(tmp_path)
    rec["sources"] = [R.file_record(d / "source.jsonl", root=d)]
    assert rec["sources"][0]["path"] == "source.jsonl"
    R.write(d / "RECEIPT.json", rec)
    assert R.check(d / "RECEIPT.json")["problems"] == ["sources: source.jsonl is relative and no root was given"]
    assert R.check(d / "RECEIPT.json", sources_root=d)["status"] == "MATCH"
    assert R.check(d / "RECEIPT.json", sources_root=d / "elsewhere")["problems"] == ["sources: source.jsonl is missing"]
    rec2, d2 = build(tmp_path / "abs")
    out = R.check(d2 / "RECEIPT.json", sources_root=tmp_path)
    assert out["status"] == "MISMATCH" and "a root cannot relocate it" in out["problems"][0]
    rec["status"] = "FAILED"
    R.write(d / "RECEIPT.json", rec)
    assert R.check(d / "RECEIPT.json", sources_root=d)["problems"] == ["the build's own status is 'FAILED'"]
    rec["status"] = "COMPLETE"
    rec["outputs"][0]["rows"] = 99
    R.write(d / "RECEIPT.json", rec)
    assert "another number of rows" in R.check(d / "RECEIPT.json", sources_root=d)["problems"][0]


def test_a_selector_from_another_copy_of_the_package_is_refused(tmp_path):
    import types

    other = types.SimpleNamespace(NAME="select", VERSION="9", SCHEMA="x", __file__=str(tmp_path / "stit" / "select.py"))
    with pytest.raises(ValueError):
        R.toolkit(other)
