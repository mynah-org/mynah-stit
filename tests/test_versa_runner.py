"""VERSA runner (examples/runners/versa_runner.py): conversion contract only. VERSA is never imported; a fake
scorer module stands in for it where a subprocess is needed."""
import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from stit import observation

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "examples" / "runners" / "versa_runner.py"
spec = importlib.util.spec_from_file_location("versa_runner", RUNNER)
vr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vr)

PROV = {"versa": {"version": "1.1.0", "git_sha": "ba953364fa1f642885136e029e4dbea1e1a8303f"},
        "weights": {"speaker": {"revision": "r1", "files": {"a.pth": {"sha256": "aa", "bytes": 1}}}}}
LIC = {"code": "Apache-2.0", "weights": "CC-BY-4.0"}


def entry(name, **kw):
    return dict({"versa": {"name": name}, "licence": LIC, "model": f"{name}-model"}, **kw)


def items(n=3, **extra):
    out = []
    for i in range(n):
        it = {"item": f"it/{i}/real", "system": "real", "lang": "it", "condition": "real", "audio": f"/a/{i}.wav",
              "ref_text": "ciao a tutti", "prompt_audio": f"/p/{i}.wav", "ref_audio": f"/r/{i}.wav", "unit": f"it/{i}"}
        it.update(extra)
        out.append(it)
    return out


def ok_row(key, name, **fields):
    return dict({"key": key, "_versa_completion": {"schema": 1, "metrics": {
        name: {"status": "success", "fields": sorted(fields)}}}}, **fields)


def one_pass(its, name, **kw):
    return [p for p in vr.plan(its, [entry(name, **kw)], exists=lambda _: True)][0]


def by(obs):
    return {(o["item"], o["measure"]): o for o in obs}


def test_runner_uses_the_standard_library_only():
    tree = ast.parse(RUNNER.read_text())
    mods = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
            for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert mods <= {"__future__", "argparse", "hashlib", "json", "math", "os", "subprocess", "sys", "time",
                    "pathlib"}, mods


def test_shipped_whitelist_is_valid_and_excludes_restricted_metrics():
    cfg = json.loads((ROOT / "examples" / "runners" / "versa_whitelist.json").read_text())
    names = [e["versa"]["name"] for e in vr.check_config(cfg)]
    assert set(names) <= set(vr.ROLES)
    for banned in ("pesq", "nisqa", "emo_vad", "noresqa", "scoreq_nr", "wvmos", "discrete_speech"):
        assert banned not in names
    for e in cfg["metrics"]:
        model = json.dumps(e["versa"])
        assert "@" in (e.get("model") or "@") or "${WEIGHTS}" in model     # pinned revision or a fetched copy
    assert [e for e in cfg["metrics"] if e["versa"]["name"] == "pseudo_mos"][0].get("proxy") is True


@pytest.mark.parametrize("cfg, msg", [
    ({"schema": "x", "metrics": [entry("vad")]}, "schema"),
    ({"schema": "stit.versa_whitelist/1", "metrics": [entry("pesq")]}, "not whitelisted"),
    ({"schema": "stit.versa_whitelist/1", "metrics": [entry("vad"), entry("vad")]}, "twice"),
    ({"schema": "stit.versa_whitelist/1", "metrics": [dict(entry("vad"), licence={"code": "MIT"})]}, "licence"),
    ({"schema": "stit.versa_whitelist/1", "metrics": []}, "no metrics"),
])
def test_config_rejects_unlisted_duplicated_or_unlicensed_metrics(cfg, msg):
    with pytest.raises(vr.UsageError, match=msg):
        vr.check_config(cfg)


def test_items_need_identity_fields_and_are_unique():
    good = json.dumps(items(1)[0])
    assert len(vr.load_items([good, ""])) == 1
    with pytest.raises(vr.UsageError, match="duplicate"):
        vr.load_items([good, good])
    with pytest.raises(vr.UsageError, match="audio"):
        vr.load_items([json.dumps({"item": "a", "system": "s", "lang": "it"})])


def test_weights_placeholder_needs_a_directory():
    assert vr.expand({"a": ["${WEIGHTS}/m"]}, "/w") == {"a": ["/w/m"]}
    with pytest.raises(vr.UsageError):
        vr.expand("${WEIGHTS}/m", None)


def test_plan_splits_passes_by_input_and_never_drops_an_item():
    its = items(4)
    its[1].pop("prompt_audio")
    its[2]["audio"] = "/a/with space.wav"
    exists = lambda p: p != "/a/3.wav"                                   # noqa: E731
    ps = vr.plan(its, [entry("vad"), entry("speaker"), entry("fwhisper_wer"), entry("mcd_f0")], exists=exists)
    assert [p["role"] for p in ps] == [None, "prompt_audio", "ref_audio", "text"]
    spk = ps[1]
    assert spk["abstain"] == {1: "input missing: prompt_audio"}
    assert "whitespace" in spk["error"][2] and spk["error"][3] == "audio file not found"
    assert list(spk["keys"]) == ["k000000"]
    for p in ps:                                                           # every item accounted for, once
        assert sorted(list(p["keys"].values()) + list(p["abstain"]) + list(p["error"])) == [0, 1, 2, 3]
    inputs = vr.versa_inputs(ps[3], its)
    assert inputs["pred.scp"] == "k000000 /a/0.wav\nk000001 /a/1.wav\n"
    assert inputs["text"].splitlines()[0] == "k000000 ciao a tutti"
    assert vr.versa_inputs(spk, its)["gt.scp"] == "k000000 /p/0.wav\n"


def test_success_failure_abstention_and_missing_rows_all_become_observations():
    its = items(5)
    p = one_pass(its, "speaker")
    rows = [ok_row("k000000", "speaker", spk_similarity=0.71),
            {"key": "k000001", "spk_similarity": None, "_versa_completion": {"metrics": {"speaker": {
                "status": "failed", "error_category": "inference", "error": "boom"}}}},
            {"key": "k000002", "spk_similarity": None,
             "_versa_completion": {"metrics": {"speaker": {"status": "abstained"}}}},
            ok_row("k000003", "speaker", spk_similarity=float("nan"))]
    obs = vr.convert(its, p, rows, PROV)
    assert len(obs) == 5 and all(observation.validate(o) == [] for o in obs)
    s = [(o["status"], o["value"]) for o in obs]
    assert s[0] == ("MEASURED", 0.71)
    assert obs[1]["status"] == "ERROR" and "boom" in obs[1]["reason"]
    assert obs[2]["status"] == "ABSTAINED"
    assert obs[3]["status"] == "ABSTAINED" and "non-finite" in obs[3]["reason"]
    assert obs[4]["status"] == "ERROR" and "no row" in obs[4]["reason"]                      # never dropped
    assert obs[0]["scope"] == {"lang": "it", "feature": None, "condition": "real", "unit": "it/0"}


def test_a_field_missing_from_a_successful_row_is_an_error_not_an_abstention():
    its = items(1)
    obs = vr.convert(its, one_pass(its, "mcd_f0"), [ok_row("k000000", "mcd_f0", mcd=4.2, f0corr=0.9)], PROV)
    st = {o["measure"]: o["status"] for o in obs}
    assert st == {"mcd": "MEASURED", "f0_corr": "MEASURED", "f0_rmse": "ERROR"}


def test_pass_errors_per_key_override_the_generic_reason():
    its = items(2)
    obs = vr.convert(its, one_pass(its, "speaker"), [], PROV, {"k000001": "VERSA scorer exited with 1: x"})
    assert "no row" in obs[0]["reason"] and obs[1]["reason"].startswith("VERSA scorer exited")


def test_vad_segments_are_summarised_and_no_speech_abstains_on_onsets():
    its = items(2)
    rows = [ok_row("k000000", "vad", vad_info=[{"start": 0.5, "end": 1.0}, {"start": 1.5, "end": 3.0}]),
            ok_row("k000001", "vad", vad_info=[])]
    b = by(vr.convert(its, one_pass(its, "vad"), rows, PROV))
    assert b[("it/0/real", "vad_speech_s")]["value"] == 2.0 and b[("it/0/real", "vad_segments")]["value"] == 2
    assert b[("it/0/real", "vad_onset_s")]["value"] == 0.5 and b[("it/0/real", "vad_offset_s")]["value"] == 3.0
    assert b[("it/1/real", "vad_segments")]["value"] == 0
    assert b[("it/1/real", "vad_onset_s")]["status"] == "ABSTAINED"


def test_lid_matches_the_item_language_and_abstains_outside_the_inventory():
    its = items(3)
    its[2]["lang"] = "xx"
    rows = [ok_row("k000000", "lid", language=[["<ita>", 0.9], ["<spa>", 0.05]]),
            ok_row("k000001", "lid", language=[["<spa>", 0.6], ["<ita>", 0.3]]),
            ok_row("k000002", "lid", language=[["<ita>", 0.9]])]
    b = by(vr.convert(its, one_pass(its, "lid", inventory=["ita", "spa"]), rows, PROV))
    assert b[("it/0/real", "lid_top1_match")]["value"] is True
    assert b[("it/1/real", "lid_top1_match")]["value"] is False
    assert b[("it/1/real", "lid_top1_match")]["detail"]["top1"] == "spa"
    assert b[("it/2/real", "lid_top1_match")]["status"] == "ABSTAINED"
    assert b[("it/2/real", "lid_top1_prob")]["status"] == "MEASURED"


def test_lid_accepts_either_code_of_a_macrolanguage():
    its = items(1, lang="sw")
    rows = [ok_row("k000000", "lid", language=[["<swh>", 0.7], ["<swa>", 0.1]])]
    obs = vr.convert(its, one_pass(its, "lid", inventory=["swa", "swh"]), rows, PROV)
    assert obs[0]["measure"] == "lid_top1_match" and obs[0]["value"] is True


def test_wer_and_cer_come_from_versa_edit_counts():
    its = items(2)
    counts = {"fwhisper_wer_delete": 1, "fwhisper_wer_replace": 1, "fwhisper_wer_equal": 2, "fwhisper_wer_insert": 1,
              "fwhisper_cer_delete": 0, "fwhisper_cer_replace": 1, "fwhisper_cer_equal": 9, "fwhisper_cer_insert": 0}
    empty = {k: 0 for k in counts}
    rows = [ok_row("k000000", "fwhisper_wer", **counts), ok_row("k000001", "fwhisper_wer", **empty)]
    b = by(vr.convert(its, one_pass(its, "fwhisper_wer"), rows, PROV))
    assert math.isclose(b[("it/0/real", "asr_wer")]["value"], 3 / 4)
    assert math.isclose(b[("it/0/real", "asr_cer")]["value"], 1 / 10)
    assert b[("it/1/real", "asr_wer")]["status"] == "ABSTAINED"                # empty cleaned reference


def test_evaluator_identity_carries_versions_hashes_and_licences():
    e = entry("speaker", proxy=True)
    ev = vr.evaluator(e, PROV)
    assert ev["name"] == "versa:speaker" and ev["version"] == "1.1.0+gba953364fa1f"
    assert ev["licence"] == LIC and ev["role"] == "proxy" and ev["upstream"]["model_revision"] == "r1"
    prov2 = json.loads(json.dumps(PROV))
    prov2["weights"]["speaker"]["files"]["a.pth"]["sha256"] = "bb"
    assert vr.evaluator(e, prov2)["weights_sha256"] != ev["weights_sha256"]
    e2 = json.loads(json.dumps(e))
    e2["versa"]["model_tag"] = "other"
    assert vr.evaluator(e2, PROV)["config_sha256"] != ev["config_sha256"]
    assert vr.evaluator(entry("mcd_f0"), PROV)["weights_sha256"] is None
    assert observation.evaluator_id(ev) != observation.evaluator_id(vr.evaluator(e2, PROV))


def test_truncated_jsonl_lines_are_skipped_and_the_culprit_of_a_crash_is_the_first_unscored_key():
    rows = vr.read_jsonl('{"key": "k1"}\n{"key": "k2"')
    assert rows == [{"key": "k1"}]
    assert vr.next_attempt(["k0", "k1", "k2"], [{"key": "k0"}]) == ("k1", ["k2"])
    assert vr.next_attempt(["k0"], [{"key": "k0"}]) == (None, [])


FAKE_SCORER = '''
import argparse, json, sys
ap = argparse.ArgumentParser()
for a in ("--score_config", "--pred", "--output_file", "--io", "--cache_folder", "--gt", "--text"):
    ap.add_argument(a)
a = ap.parse_args()
cfg = json.load(open(a.score_config))
with open(a.output_file, "w") as f:
    for line in open(a.pred):
        key, path = line.split()
        if "loadfail" in cfg[0].get("mode", ""):
            sys.exit("Failed to load metric")
        if "crash" in path:
            sys.exit("cannot read " + path)
        f.write(json.dumps({"key": key, "spk_similarity": 0.5, "_versa_completion": {"metrics": {
            "speaker": {"status": "success"}}}}) + "\\n")
        f.flush()
'''


@pytest.fixture
def fake_versa(tmp_path, monkeypatch):
    pkg = tmp_path / "fake" / "versa" / "bin"
    pkg.mkdir(parents=True)
    for d in (pkg.parent, pkg):
        (d / "__init__.py").write_text("")
    (pkg / "scorer.py").write_text(FAKE_SCORER)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    return tmp_path


def test_a_crashing_item_is_isolated_and_the_rest_are_still_scored(fake_versa):
    its = items(4)
    its[1]["audio"] = "/a/crash.wav"
    p = one_pass(its, "speaker")
    rows, errors, timing = vr.run_pass(p, its, fake_versa / "work", None, sys.executable, 60)
    assert sorted(r["key"] for r in rows) == ["k000000", "k000002", "k000003"]
    assert list(errors) == ["k000001"] and "cannot read /a/crash.wav" in errors["k000001"]
    assert len(timing["invocations"]) == 2
    obs = vr.convert(its, p, rows, PROV, errors)
    assert [o["status"] for o in obs] == ["MEASURED", "ERROR", "MEASURED", "MEASURED"]


def test_a_metric_that_fails_to_load_fails_every_item_with_the_same_reason(fake_versa):
    its = items(3)
    p = one_pass(its, "speaker")
    p["entries"][0]["versa"]["mode"] = "loadfail"
    rows, errors, timing = vr.run_pass(p, its, fake_versa / "work", None, sys.executable, 60)
    assert rows == [] and sorted(errors) == ["k000000", "k000001", "k000002"]
    assert all(v.startswith("VERSA invocation failed before scoring any item") for v in errors.values())
    assert len(timing["invocations"]) == 2
