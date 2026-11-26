"""Base class of model profiles (see ``stit.profiles`` for the extension contract)."""
from __future__ import annotations


class Profile:
    name: str = ""
    version: str = "0"           # bumped whenever a rule, threshold or measurement of the profile changes
    description: str = ""
    requirements: list = []

    def validate(self, manifest: str, valid: str | None = None, rule=None, **options) -> dict:  # pragma: no cover
        raise NotImplementedError
