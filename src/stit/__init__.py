"""STIT, the Speech Training Integrity Toolkit: profile speech datasets, validate them against a model's training
contract, compare datasets, and gate checkpoints on regression reports. CPU only, read-only on datasets."""
from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "profile_dataset", "validate", "compare", "gate"]


def profile_dataset(manifest: str, **kw) -> dict:
    """Model-agnostic profile of a manifest (see stit.profile.run)."""
    from .profile import run
    return run(manifest, **kw)


def validate(manifest: str, profile: str = "pocket_tts_phonemic", **kw) -> dict:
    """Validate a manifest against a model profile (see stit.profiles)."""
    from .profiles import get
    return get(profile).validate(manifest, **kw)


def compare(a: dict, b: dict, **kw) -> dict:
    """Distribution shift between two profile reports (see stit.compare.compare_profiles)."""
    from .compare import compare_profiles
    return compare_profiles(a, b, **kw)


def gate(spec: dict, candidate: dict, baseline: dict | None = None, **kw) -> dict:
    """Promotion gate of a candidate's metrics (see stit.gate.evaluate)."""
    from .gate import evaluate
    return evaluate(spec, candidate, baseline, **kw)
