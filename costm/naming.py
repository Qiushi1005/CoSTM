"""Canonical CoSTM names used by configuration readers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar


T = TypeVar("T")


def canonical_name(value: str) -> str:
    """Return a validated canonical identifier."""

    if not isinstance(value, str) or not value:
        raise ValueError("canonical identifier must be a non-empty string")
    return value


def canonical_keys(values: Mapping[str, T]) -> dict[str, T]:
    """Validate mapping keys while rejecting duplicates."""

    normalized: dict[str, T] = {}
    for key, value in values.items():
        canonical = canonical_name(key)
        if canonical in normalized:
            raise ValueError(f"duplicate mechanism aliases for {canonical}")
        normalized[canonical] = value
    return normalized


def aliased_value(values: Mapping[str, T], canonical: str, legacy: str) -> T | None:
    """Read a preferred field with one explicitly supplied compatibility key."""

    if canonical in values and legacy in values:
        raise ValueError(f"both {canonical} and legacy {legacy} are present")
    if canonical in values:
        return values[canonical]
    return values.get(legacy)
