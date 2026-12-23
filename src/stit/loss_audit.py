"""stit.loss_audit: checks on what a trainer optimises and logs, independent of the model (pure Python).

Three defects, each found once in a real campaign and each invisible in the usual dashboards:

- ``trainable_objective_weights``: a parameter that belongs to the LOSS (a learned uncertainty / log-variance
  weight, a temperature, a balancing coefficient) sits in an optimiser group. The optimiser then lowers the logged
  loss by moving the weight, and the weight's own gradient can dominate a clipped gradient norm. FAIL unless the
  parameter is declared as intended.
- ``common_linear_drift``: several logged loss series that should respond differently (conditional, unconditional,
  unseen data) fall along straight lines of the same slope. A shared additive term is moving; the series are not a
  quality measure across steps or runs. WARNING (a reason to look, not a cause).
- ``missing_report_keys``: a readout averages a field that the scorer never writes, so the column silently prints
  zero. FAIL for a key present in no record, NOT_MEASURED rows are counted for keys present in only some.

Nothing here reads a framework object: callers pass parameter names, (step, value) series and plain records.
"""
from __future__ import annotations

import fnmatch
import math

from .verdict import FAIL, PASS, WARNING, Finding

OBJECTIVE_PATTERNS = ("*loss*", "*objective*", "*criterion*", "flow.*", "*.flow.*", "*logvar*", "*log_var*", "*w_s_t*",
                      "*uncertainty*", "*temperature*")


def trainable_objective_weights(trainable: list[str], model_prefixes: tuple[str, ...], allowed: tuple[str, ...] = (),
                                patterns: tuple[str, ...] = OBJECTIVE_PATTERNS) -> list[Finding]:
    """`trainable`: qualified names of the parameters given to the optimiser. A name outside every `model_prefixes`
    entry, or matching an objective pattern, is a parameter of the objective; `allowed` (glob patterns) declares the
    ones trained on purpose."""
    hits = []
    for name in trainable:
        if any(fnmatch.fnmatch(name, a) for a in allowed):
            continue
        outside = not any(name.startswith(p) for p in model_prefixes)
        if outside or any(fnmatch.fnmatch(name, p) for p in patterns):
            hits.append(name)
    if not hits:
        return [Finding("objective.trainable_loss_weight", PASS,
                        f"{len(trainable)} trainable parameters, none belongs to the objective")]
    return [Finding("objective.trainable_loss_weight", FAIL,
                    f"{len(hits)} trainable parameter(s) belong to the objective, not to the model",
                    "freeze them at a documented reference value and keep them out of the optimiser, the clipped "
                    "groups and any weight average; or declare them in `allowed` and log the unweighted terms",
                    value=len(hits), examples=sorted(hits)[:8])]


def _line(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Least-squares slope and R^2 of value over step; None with fewer than 3 points or no step spread."""
    n = len(points)
    if n < 3:
        return None
    mx, my = sum(p[0] for p in points) / n, sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    if sxx == 0:
        return None
    slope = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx
    if syy == 0:
        return 0.0, 1.0
    r2 = (slope * slope * sxx) / syy
    return slope, r2


def common_linear_drift(series: dict[str, list[tuple[float, float]]], *, min_series: int = 3, min_points: int = 5,
                        min_r2: float = 0.97, max_spread: float = 0.35, after_step: float = 0.0) -> list[Finding]:
    """Series that all fall (or rise) linearly with nearly the same slope after `after_step`. `max_spread` is
    (max - min) / |median| of the slopes. Unrelated series do this by chance only over short windows, hence
    `min_points`; a real learning curve bends, hence `min_r2`."""
    fits = {}
    for name, pts in series.items():
        pts = [(float(s), float(v)) for s, v in pts if s >= after_step and v is not None and math.isfinite(v)]
        if len(pts) >= min_points:
            fit = _line(pts)
            if fit is not None and fit[1] >= min_r2 and fit[0] != 0:
                fits[name] = fit[0]
    if len(fits) < min_series:
        return [Finding("loss.common_linear_drift", PASS, f"{len(fits)} linear series: no common drift to test",
                        kind="statistical")]
    slopes = sorted(fits.values())
    median = slopes[len(slopes) // 2]
    spread = (slopes[-1] - slopes[0]) / abs(median)
    same_sign = slopes[0] * slopes[-1] > 0
    if not same_sign or spread > max_spread:
        return [Finding("loss.common_linear_drift", PASS,
                        f"slopes of {len(fits)} linear series differ (spread {spread:.2f})",
                        kind="statistical", value=round(spread, 3), threshold=max_spread)]
    return [Finding("loss.common_linear_drift", WARNING,
                    f"{len(fits)} loss series move linearly with the same slope "
                    f"({median:.3g} per step, spread {spread:.2f}): "
                    "a shared additive term may be drifting",
                    "check for a trainable weight inside the objective; compare runs on the unweighted terms or on "
                    "free-running measures, not on these series", kind="statistical", value=median,
                    threshold=max_spread,
                    examples=[f"{k}: {v:.3g}" for k, v in sorted(fits.items())])]


def missing_report_keys(records: list[dict], required: list[str]) -> list[Finding]:
    """A reporting step is about to aggregate `required` fields of `records`."""
    out = []
    n = len(records)
    for key in required:
        have = sum(1 for r in records if r.get(key) is not None)
        if n and have == n:
            continue
        if have == 0:
            out.append(Finding("report.missing_key", FAIL, f"no record carries {key!r} ({n} records)",
                               "read the field the scorer writes; never substitute zero for an absent value",
                               value=0, examples=sorted({k for r in records[:20] for k in r})[:12]))
        else:
            out.append(Finding("report.partial_key", WARNING, f"{n - have} of {n} records lack {key!r}",
                               "report them as not measured; keep them out of the mean", kind="statistical",
                               value=n - have))
    return out or [Finding("report.missing_key", PASS, f"{len(required)} field(s) present in all {n} records")]
