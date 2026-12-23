"""stit.loss_audit: trainable objective weights, common linear drift of logged losses, missing report keys."""
import math

from stit import loss_audit as L
from stit.verdict import FAIL, PASS, WARNING


def test_case_trainable_loss_weight():
    """A learned log-variance of the loss, zero at release, left in the optimiser's backbone group."""
    names = ["model.backbone.layers.0.weight", "model.head.weight", "flow.w_s_t.6.bias", "flow.w_s_t.0.weight"]
    f = L.trainable_objective_weights(names, model_prefixes=("model.",))[0]
    assert f.level == FAIL and f.check == "objective.trainable_loss_weight" and f.value == 2
    assert f.examples == ["flow.w_s_t.0.weight", "flow.w_s_t.6.bias"]
    assert L.trainable_objective_weights(names[:2], model_prefixes=("model.",))[0].level == PASS
    # a weight trained on purpose is declared, not silently accepted
    assert L.trainable_objective_weights(names, model_prefixes=("model.",), allowed=("flow.w_s_t.*",))[0].level == PASS
    # a parameter under the model prefix is still caught by its name
    assert L.trainable_objective_weights(["model.loss_logvar"], model_prefixes=("model.",))[0].level == FAIL


def _curve(start, slope, steps, bend=0.0):
    return [(s, start + slope * s + bend * math.exp(-s / 800.0)) for s in steps]


def test_case_common_linear_drift_of_logged_losses():
    """Conditional, unconditional and unseen-language losses all falling by the same amount per step: the model did
    not improve equally on the three, an additive term of the objective moved."""
    steps = list(range(3000, 8001, 500))
    series = {"dev": _curve(0.280, -7.6e-6, steps), "dev_uncond": _curve(0.340, -6.9e-6, steps),
              "unseen": _curve(0.460, -6.2e-6, steps)}
    f = L.common_linear_drift(series)[0]
    assert f.level == WARNING and f.kind == "statistical" and abs(f.value + 6.9e-6) < 1e-9 and len(f.examples) == 3


def test_real_learning_curves_do_not_trigger():
    steps = list(range(0, 8001, 500))
    bending = {"dev": _curve(0.25, 0.0, steps, bend=0.10), "dev_uncond": _curve(0.33, 0.0, steps, bend=0.03),
               "unseen": _curve(0.45, 0.0, steps, bend=0.05)}
    assert L.common_linear_drift(bending)[0].level == PASS                  # curved, not linear
    different = {"dev": _curve(0.28, -8e-6, steps), "dev_uncond": _curve(0.34, -1e-6, steps),
                 "unseen": _curve(0.46, +2e-6, steps)}
    assert L.common_linear_drift(different)[0].level == PASS                # linear, different slopes
    assert L.common_linear_drift({"dev": _curve(0.28, -8e-6, steps)})[0].level == PASS   # nothing to compare
    curves = {"a": _curve(1, -1e-5, steps), "b": _curve(2, -1e-5, steps), "c": _curve(3, -1e-5, steps)}
    short = {k: v[:3] for k, v in curves.items()}
    assert L.common_linear_drift(short)[0].level == PASS                    # too few points


def test_case_report_reads_a_key_the_scorer_never_writes():
    """A table averaged `deletion_rate` while the scorer wrote the count `del` and the length `n`: it printed 0.000."""
    recs = [{"per": 0.3, "del": 2, "n": 10}, {"per": 0.1, "del": 0, "n": 12}, {"per": None, "del": 1, "n": 9}]
    fs = {f.check: f for f in L.missing_report_keys(recs, ["per", "deletion_rate", "n"])}
    assert fs["report.missing_key"].level == FAIL and "deletion_rate" in fs["report.missing_key"].message
    assert fs["report.partial_key"].level == WARNING and fs["report.partial_key"].value == 1
    assert L.missing_report_keys(recs, ["del", "n"])[0].level == PASS
