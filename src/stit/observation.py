"""Observations: what one evaluator measured on one item (schema ``stit.observation/0``, JSONL; stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). STIT never runs a model: an evaluator, built in (deterministic,
pure Python) or external (any process, any environment), writes one JSON object per line:

    {"schema": "stit.observation/0",
     "item": "it/12/clone/s5",                 # the item key, the same key as the attempted universe
     "system": "candidate-a",                  # the system that produced the artifact (checkpoint, runtime, ...)
     "evaluator": {"name": "text_tail", "version": "1", "weights_sha256": null, "config_sha256": "..."},
     "measure": "tail_missing",                # what was measured
     "value": true,                            # number | bool | null (null only with ABSTAINED / ERROR)
     "unit": null,
     "status": "MEASURED",                     # MEASURED | ABSTAINED | ERROR
     "reason": "",                             # why ABSTAINED / ERROR (required for those)
     "scope": {"lang": "it", "feature": null, "condition": "clone"}}

ABSTAINED is an evaluator's explicit "I cannot judge this item" (unreadable transcript, too short, wrong script);
it is never a pass and never silently dropped: suites count it in the denominator. ERROR is a runner failure.
The evaluator identity (name + version + weights / config hashes) is part of every observation so that a number is
never compared across evaluator versions without the report saying so.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "stit.observation/0"
MEASURED, ABSTAINED, ERROR = "MEASURED", "ABSTAINED", "ERROR"
STATUSES = (MEASURED, ABSTAINED, ERROR)


def config_sha256(config: dict) -> str:
    """Hash of an evaluator configuration (canonical JSON) (pure)."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def evaluator_id(ev: dict) -> str:
    """A stable identity string: name@version[+w:<12>][+c:<12>] (pure)."""
    s = f"{ev['name']}@{ev.get('version', '?')}"
    if ev.get("weights_sha256"):
        s += f"+w:{ev['weights_sha256'][:12]}"
    if ev.get("config_sha256"):
        s += f"+c:{ev['config_sha256'][:12]}"
    if ev.get("upstream"):                       # the recogniser / normaliser whose output this evaluator reads
        s += f"+u:{config_sha256({'u': ev['upstream']})[:12]}"
    if ev.get("alignment"):                      # how two recordings were time-aligned (MCD / F0)
        s += f"+a:{ev['alignment'].get('method')}"
    return s


def make(item: str, system: str, evaluator: dict, measure: str, value=None, status: str = MEASURED,
         reason: str = "", unit=None, lang=None, feature=None, condition=None, cluster=None) -> dict:
    """One observation (pure)."""
    o = {"schema": SCHEMA, "item": str(item), "system": system, "evaluator": dict(evaluator), "measure": measure,
         "value": value, "unit": unit, "status": status, "reason": reason,
         "scope": {"lang": lang, "feature": feature, "condition": condition}}
    if cluster is not None:
        o["scope"]["unit"] = cluster
    problems = validate(o)
    if problems:
        raise ValueError("; ".join(problems))
    return o


def validate(o: dict) -> list:
    """Schema problems of one observation, [] when valid (pure)."""
    p = []
    if o.get("schema") != SCHEMA:
        p.append(f"schema must be {SCHEMA}")
    for k in ("item", "system", "measure"):
        if not isinstance(o.get(k), str) or not o.get(k):
            p.append(f"{k} must be a non-empty string")
    ev = o.get("evaluator")
    if not isinstance(ev, dict) or not ev.get("name") or not ev.get("version"):
        p.append("evaluator needs name and version")
    st = o.get("status")
    if st not in STATUSES:
        p.append(f"status must be one of {STATUSES}")
    v = o.get("value")
    if st == MEASURED and (v is None or not isinstance(v, (bool, int, float))):
        p.append("a MEASURED observation needs a numeric or boolean value")
    elif st == MEASURED and isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        p.append("a MEASURED value must be finite (NaN / inf is not a measurement)")
    if st in (ABSTAINED, ERROR) and not o.get("reason"):
        p.append(f"{st} needs a reason")
    if not isinstance(o.get("scope"), dict):
        p.append("scope must be an object")
    return p


def load(path: str) -> list:
    """Observations from a JSONL file; raises on the first invalid line, naming it (reads the file)."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        o = json.loads(line)
        problems = validate(o)
        if problems:
            raise ValueError(f"{path}:{n}: " + "; ".join(problems))
        out.append(o)
    return out


def dump(obs: list, path: str) -> None:
    """Write observations as JSONL, one sorted-key object per line (writes the file)."""
    Path(path).write_text("".join(json.dumps(o, sort_keys=True, ensure_ascii=False) + "\n" for o in obs),
                          encoding="utf-8")


def select(obs: list, measure: str, system: str | None = None, evaluator: str | None = None) -> dict:
    """{item: observation} for one measure (and system / evaluator name); a duplicate item is an error (pure)."""
    out = {}
    for o in obs:
        if o["measure"] != measure or (system and o["system"] != system) or \
                (evaluator and o["evaluator"]["name"] != evaluator):
            continue
        if o["item"] in out:
            raise ValueError(f"two observations of {measure} for item {o['item']} ({o['system']})")
        out[o["item"]] = o
    return out


def identities(obs: list) -> list:
    """The distinct evaluator identities of a set of observations (pure)."""
    return sorted({evaluator_id(o["evaluator"]) for o in obs})
