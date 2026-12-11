"""Drift detection: from-scratch implementations (PSI, KS, MMD, Cramer, JS).

Rationale: vendoring a library hides threshold semantics we must audit in
meta-evaluation. These primitives are tested against closed-form values and
cross-checked against alibi-detect on shared fixtures (optional extra).

Exports are lazy (PEP 562) so importing the package - or a light detector
like PSI - never pulls torch into the API hot path.
"""

from __future__ import annotations

from typing import Any

_LAZY = {
    "psi": "psi",
    "psi_per_bin": "psi",
    "ks_two_sample": "ks",
    "KsResult": "ks",
    "mmd_two_sample": "mmd",
    "MmdResult": "mmd",
    "cramer_chi2": "categorical",
    "jensen_shannon": "categorical",
    "psi_categorical": "categorical",
    "SlidingWindow": "windows",
    "ReferenceWindow": "windows",
    "subsample": "windows",
    "run_scan": "engine",
    "DriftVerdict": "engine",
    "ScanConfig": "engine",
}

__all__ = sorted(_LAZY)


def __getattr__(name: str) -> Any:
    import importlib

    if name in _LAZY:
        module = importlib.import_module(f".{_LAZY[name]}", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
