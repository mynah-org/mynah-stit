"""Model-specific training contracts ("profiles").

A profile turns objective measurements into a verdict for ONE model's training recipe: what the trainer requires
(hard FAIL when violated) and which measured data properties are risky for it (WARNING / HOLD with thresholds).
The measurements themselves live in the core modules and know nothing about any model.

Extension point (documented, only ``pocket_tts_phonemic`` is implemented):

    class Profile:
        name: str                      # registry key, used by `stit validate --profile NAME`
        description: str
        requirements: list[str]        # the verified trainer rules the profile encodes, with their source
        def validate(self, manifest, valid=None, rule=None, **options) -> dict
            # returns a report dict with "findings" (Finding.to_dict()), "verdict", and profile-specific sections

Future profiles that fit this interface (NOT implemented): an ASR profile (transcript normalisation, audio /
text length ratio, alignment coverage), a streaming TTS profile (chunk boundaries, look-ahead), a full-duplex
profile (turn layout, idle / silence target frames, interruption validity). Each should reuse the core
measurements and add only its contract.
"""
from __future__ import annotations

from .pocket_tts_phonemic import PocketTTSPhonemic

REGISTRY = {p.name: p for p in (PocketTTSPhonemic(),)}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"unknown profile {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]
