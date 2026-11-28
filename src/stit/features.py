"""Shared acoustic feature layer ``stit.features/0``: arrays about one audio file, keyed by its content and by the
extractor's identity (numpy + soundfile only).

A feature record belongs to (audio content, extractor identity). It has no item, no system, no measure and no
verdict, and nothing in it is derived from a transcript or a label: alignment, token spans and pooling are the
separate, label-dependent layer in ``stit.tokens``. Keeping labels out of the key is the structural guard against a
label moving the window it is measured in.

Identity and key
    The extractor identity is ``name, version, kind, code, weights_sha256, revision, config_sha256, input,
    numeric``. Licence notes and the runtime block are recorded and never hashed. The record key is the sha256 of
    (schema, sha256 of the audio FILE BYTES, extractor identity). The sha256 of the decoded float32 samples
    (``pcm_sha256``, the ``stit.faults.audio_sha256`` definition) is stored too, so the same samples in another
    container can be recognised; it is never used silently as the key.

Store
    The layout and write discipline are those of the direct runner's feature store (``<root>/<key[:2]>/<key>.npz``,
    temporary file + ``os.replace``, a damaged entry counts as a miss), so the two stores are one design. This store
    adds a sidecar ``<key>.json`` with the record (provenance, track time bases, payload sha256) and verifies the
    payload against it on read. There is no shared index file: every entry is written atomically on its own, so
    worker processes can share a store, and ``FeatureStore.records()`` is the index.

Invalidation
    A record is valid only if its key is the one asked for, its schema matches, its payload sha256 matches and the
    extractor's canary (a fixed synthetic clip generated in code) reproduces on this host class. A STIT version
    change does not drop the store: an extractor carries its own ``version``, bumped whenever its numbers can change.
    ERROR records are never stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

SCHEMA = "stit.features/0"
STATUSES = ("MEASURED", "ABSTAINED", "ERROR")
IDENTITY_KEYS = ("name", "version", "kind", "code", "weights_sha256", "revision", "config_sha256", "input", "numeric")
CANARY_SR = 16000
CANARY_SEED = 20261127


# --------------------------------------------------------------------------------------------- hashing (pure)
def sha256_json(obj) -> str:
    """sha256 of canonical JSON (sorted keys, UTF-8), the convention of the VERSA runner's cache keys."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm_sha256(x: np.ndarray) -> str:
    """sha256 of the float32 samples, independent of the container (same definition as ``faults.audio_sha256``)."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def arrays_sha256(arrays: dict) -> str:
    """Content hash of a dict of arrays: names, dtypes, shapes and bytes, in name order (pure)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(json.dumps([k, a.dtype.str, list(a.shape)]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- identity (pure)
def extractor_identity(name: str, version: str, kind: str, config: dict, input: dict, numeric: str = "cpu-fp32",
                       code: dict | None = None, weights_sha256: str | None = None,
                       revision: str | None = None) -> dict:
    """The identity an extractor's numbers depend on. ``kind`` is ``dsp`` or ``neural``; ``input`` states the
    sample rate policy, channel, normalisation and window (``whole-file`` or a crop policy: a transformer frame
    depends on the whole input, so a cropped clip is another identity)."""
    if kind not in ("dsp", "neural"):
        raise ValueError(f"kind must be dsp or neural, not {kind!r}")
    if kind == "neural" and not weights_sha256:
        raise ValueError("a neural extractor needs weights_sha256")
    for k in ("samplerate", "channel", "window"):
        if k not in input:
            raise ValueError(f"input.{k} is required")
    return {"name": name, "version": str(version), "kind": kind, "code": dict(code or {}),
            "weights_sha256": weights_sha256, "revision": revision, "config_sha256": sha256_json(config),
            "input": dict(input), "numeric": numeric}


def extractor_id(identity: dict) -> str:
    """Short readable identity for ``upstream`` lists: ``name@version+<16 hex>`` (pure)."""
    return f"{identity['name']}@{identity['version']}+{sha256_json({k: identity[k] for k in IDENTITY_KEYS})[:16]}"


def record_key(audio_sha256: str, identity: dict) -> str:
    return sha256_json({"schema": SCHEMA, "audio_sha256": audio_sha256,
                        "extractor": {k: identity[k] for k in IDENTITY_KEYS}})


def host_class() -> str:
    return f"{platform.machine().lower() or 'unknown'}-cpu"


# --------------------------------------------------------------------------------------------- records (pure)
def make_record(audio: dict, identity: dict, config: dict, tracks: dict, status: str = "MEASURED",
                reason: str = "", licence: dict | None = None, runtime: dict | None = None) -> dict:
    """A ``stit.features/0`` record without its payload block (added by the store)."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    return {"schema": SCHEMA, "audio": dict(audio), "extractor": {**identity, "config": config,
                                                                  "licence": dict(licence or {})},
            "id": record_key(audio["sha256"], identity), "tracks": tracks, "status": status, "reason": reason,
            "runtime": dict(runtime or {})}


def validate(rec: dict) -> list:
    """Problems of a record (empty = valid) (pure)."""
    p = []
    if rec.get("schema") != SCHEMA:
        p.append(f"schema is {rec.get('schema')!r}, not {SCHEMA}")
    a = rec.get("audio") or {}
    if not isinstance(a.get("sha256"), str) or len(a.get("sha256", "")) != 64:
        p.append("audio.sha256 missing")
    ex = rec.get("extractor") or {}
    missing = [k for k in IDENTITY_KEYS if k not in ex]
    if missing:
        p.append(f"extractor identity incomplete: {missing}")
    elif rec.get("id") != record_key(a.get("sha256", ""), ex):
        p.append("id does not match (audio sha256, extractor identity)")
    if rec.get("status") not in STATUSES:
        p.append(f"status {rec.get('status')!r}")
    if rec.get("status") == "MEASURED":
        for name, t in (rec.get("tracks") or {}).items():
            for k in ("shape", "dtype", "hop_s", "offset_s"):
                if k not in t:
                    p.append(f"track {name}: {k} missing")
    elif not rec.get("reason"):
        p.append("a non-MEASURED record needs a reason")
    return p


def track_info(a: np.ndarray, hop_s: float | None, offset_s: float | None, unit: str | None = None,
               columns: list | None = None) -> dict:
    """Time base of one track: ``hop_s`` and ``offset_s`` = centre of frame 0. Event tracks (spans) use None."""
    return {"shape": list(a.shape), "dtype": a.dtype.str, "hop_s": hop_s, "offset_s": offset_s, "unit": unit,
            "columns": list(columns) if columns else None}


# --------------------------------------------------------------------------------------------- store
class FeatureStore:
    """A directory of ``<key[:2]>/<key>.npz`` payloads with ``<key>.json`` records. ``get`` / ``put`` / ``path``
    keep the direct runner's store interface; ``read`` / ``write`` add the record and its verification."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def meta_path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str):
        p = self.path(key)
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                return {k: z[k] for k in z.files}
        except Exception:                                   # noqa: BLE001 (a damaged entry is just recomputed)
            return None

    def put(self, key: str, arrays: dict) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, p)

    def write(self, rec: dict, arrays: dict) -> dict:
        """Store a MEASURED or ABSTAINED record with its arrays; returns the record with its payload block.
        ERROR records are refused (never cached)."""
        if rec.get("status") == "ERROR":
            raise ValueError("ERROR records are never stored")
        probs = validate(rec)
        if probs:
            raise ValueError("; ".join(probs))
        key = rec["id"]
        self.put(key, arrays)
        out = dict(rec, payload={"path": str(self.path(key).relative_to(self.root)),
                                 "sha256": arrays_sha256(arrays), "bytes": self.path(key).stat().st_size})
        m = self.meta_path(key)
        tmp = m.with_name(f"{m.stem}.{os.getpid()}.tmp.json")
        tmp.write_text(json.dumps(out, sort_keys=True, ensure_ascii=False, indent=1))
        os.replace(tmp, m)
        return out

    def read(self, key: str):
        """(record, arrays, reason): record and arrays None with a reason when the entry is missing, damaged or
        does not verify; reason "" when valid."""
        m = self.meta_path(key)
        if not m.exists():
            return None, None, "missing"
        try:
            rec = json.loads(m.read_text())
        except (OSError, json.JSONDecodeError):
            return None, None, "record unreadable"
        if rec.get("id") != key:
            return None, None, "record id differs from its key"
        probs = validate(rec)
        if probs:
            return None, None, "; ".join(probs)
        arrays = self.get(key)
        if arrays is None:
            return None, None, "payload missing or unreadable"
        if arrays_sha256(arrays) != (rec.get("payload") or {}).get("sha256"):
            return None, None, "payload sha256 mismatch"
        return rec, arrays, ""

    def records(self):
        """Every record in the store (the index), sorted by key."""
        for m in sorted(self.root.glob("??/*.json")):
            if ".tmp." in m.name:
                continue
            try:
                yield json.loads(m.read_text())
            except (OSError, json.JSONDecodeError):
                continue


# --------------------------------------------------------------------------------------------- extractors
class Extractor:
    """An extractor: identity fields + ``fn(x, sr, config) -> {track: (array, info)}``. ``x`` is the first channel as
    float64 at the file's rate when ``input.samplerate`` is ``native``; an extractor with a fixed rate resamples
    itself (and names its resampler in ``input``)."""

    def __init__(self, name, version, kind, config, input, fn, numeric="cpu-fp32", code=None, weights_sha256=None,
                 revision=None, licence=None, tolerance=0.0, min_seconds=0.05, max_seconds=None):
        self.identity = extractor_identity(name, version, kind, config, input, numeric, code, weights_sha256,
                                           revision)
        self.config, self.fn, self.licence = config, fn, dict(licence or {})
        self.tolerance, self.min_seconds = float(tolerance), float(min_seconds)
        self.max_seconds = None if max_seconds is None else float(max_seconds)

    @property
    def id(self) -> str:
        return extractor_id(self.identity)


def input_problems(x: np.ndarray, sr: int, min_seconds: float = 0.05, max_seconds: float | None = None) -> tuple:
    """(status | None, reason) of decoded audio before any extractor (pure). ERROR = the data cannot be trusted;
    ABSTAINED = readable but not measurable. A subset of the VERSA runner's input checks."""
    if not (1000 <= sr <= 384000):
        return "ERROR", f"implausible sample rate {sr} Hz"
    if not np.all(np.isfinite(x)):
        return "ERROR", "NaN or inf samples"
    if len(x) < min_seconds * sr:
        return "ABSTAINED", f"shorter than {min_seconds} s"
    if max_seconds is not None and len(x) > max_seconds * sr:
        return "ABSTAINED", f"longer than {max_seconds} s (the extractor's input limit)"
    if float(np.max(np.abs(x))) == 0.0:
        return "ABSTAINED", "digital silence"
    return None, ""


def load_first_channel(path: str) -> tuple:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    return np.ascontiguousarray(x[:, 0]), int(sr)


def _run(ex: Extractor, x: np.ndarray, sr: int) -> tuple:
    out = ex.fn(x, sr, ex.config)
    arrays = {k: np.asarray(v[0]) for k, v in out.items()}
    tracks = {k: v[1] for k, v in out.items()}
    return arrays, tracks


def extract(path: str, ex: Extractor, store: FeatureStore | None = None, runtime: dict | None = None) -> tuple:
    """(record, arrays) of one file. A valid stored record is returned as is; otherwise the features are computed
    and stored (ERROR records are returned, never stored)."""
    sha = file_sha256(path)
    key = record_key(sha, ex.identity)
    if store is not None:
        rec, arrays, _ = store.read(key)
        if rec is not None:
            return rec, arrays
    x, sr = load_first_channel(path)
    audio = {"sha256": sha, "pcm_sha256": pcm_sha256(x), "samplerate": sr, "frames": int(len(x)),
             "duration_s": round(len(x) / sr, 6)}
    st, why = input_problems(x, sr, ex.min_seconds, ex.max_seconds)
    arrays, tracks = {}, {}
    if st is None:
        try:
            arrays, tracks = _run(ex, x, sr)
            st = "MEASURED"
        except Exception as e:                              # noqa: BLE001 (reported per file, never fatal)
            st, why = "ERROR", f"{type(e).__name__}: {str(e)[:200]}"
    rec = make_record(audio, ex.identity, ex.config, tracks, st, why, ex.licence,
                      dict(runtime or {}, host_class=host_class()))
    if store is not None and st != "ERROR":
        rec = store.write(rec, arrays)
    return rec, arrays


# --------------------------------------------------------------------------------------------- canary
def canary_clip(sr: int = CANARY_SR, seconds: float = 1.5) -> np.ndarray:
    """The fixed synthetic canary: a 100 Hz to 4 kHz tone sweep with harmonics, seeded noise bursts and a silent
    gap (generated in code, no audio file) (pure, deterministic)."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f = 100.0 * (40.0 ** (t / seconds))                    # exponential sweep 100 Hz -> 4 kHz
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = 0.3 * np.sin(ph) + 0.1 * np.sin(2 * ph) + 0.05 * np.sin(3 * ph)
    rng = np.random.default_rng(CANARY_SEED)
    x += 0.02 * rng.standard_normal(n)
    x[int(0.5 * sr):int(0.6 * sr)] = 0.0                    # silent gap
    x[int(1.0 * sr):int(1.05 * sr)] += 0.3 * rng.standard_normal(int(0.05 * sr))   # noise burst
    return x.astype(np.float64)


def canary_check(ex: Extractor, root, host: str | None = None) -> dict:
    """Recompute ``ex`` on the canary and compare with the copy stored at first use on this host class.
    Status: ``stored`` (first use), ``match`` (every array within tolerance), ``STALE`` (a deviation above the
    tolerance, or a changed set of arrays / shapes: features of this identity on this host must be recomputed)."""
    host = host or host_class()
    d = Path(root) / "canary" / sha256_json({k: ex.identity[k] for k in IDENTITY_KEYS})[:32]
    p = d / f"{host}.npz"
    arrays, _ = _run(ex, canary_clip(), CANARY_SR)
    if not p.exists():
        d.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, p)
        (d / f"{host}.json").write_text(json.dumps({"schema": SCHEMA, "extractor": ex.id, "host_class": host,
                                                    "sha256": arrays_sha256(arrays)}, sort_keys=True))
        return {"status": "stored", "extractor": ex.id, "host_class": host, "max_dev": 0.0}
    with np.load(p, allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files}
    if set(ref) != set(arrays) or any(ref[k].shape != arrays[k].shape for k in ref):
        return {"status": "STALE", "extractor": ex.id, "host_class": host, "max_dev": None,
                "reason": "array names or shapes changed"}
    dev = 0.0
    for k in ref:
        a, b = ref[k].astype(np.float64), arrays[k].astype(np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        if np.any(np.isnan(a) != np.isnan(b)):
            return {"status": "STALE", "extractor": ex.id, "host_class": host, "max_dev": None,
                    "reason": f"{k}: missing values moved"}
        diff = np.where(both_nan, 0.0, np.abs(a - b))
        if not diff.size:
            continue
        # tolerance 0: exact. Otherwise relative to the array's largest magnitude (an elementwise ratio would
        # explode on near-zero activations).
        scale = max(float(np.nanmax(np.abs(a))), 1e-12) if ex.tolerance > 0 else 1.0
        dev = max(dev, float(np.max(diff)) / scale)
    return {"status": "match" if dev <= ex.tolerance else "STALE", "extractor": ex.id, "host_class": host,
            "max_dev": dev, "tolerance": ex.tolerance}
