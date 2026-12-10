"""Compatibility shim for the licensed MANO files and legacy chumpy loader."""

from __future__ import annotations

import inspect

import numpy as np


def enable_legacy_mano_loading() -> None:
    """Restore names removed after the legacy MANO/chumpy release."""

    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
    aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)
