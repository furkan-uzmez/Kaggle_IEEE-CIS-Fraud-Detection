"""Column-group helpers for IEEE-CIS feature selection.

Prediction-time safe only: pure column selection / renaming, no fit-on-full-df
statistics, no target encoding.
"""

from __future__ import annotations

from ieee_fraud.config import ID_COL, TARGET_COL

# Explicit identity-side names from train_identity (+ coverage flag from join).
_IDENTITY_EXACT = frozenset({"DeviceType", "DeviceInfo", "has_identity"})


def is_identity_column(name: str) -> bool:
    """True for identity table columns and the join coverage flag."""
    if name in _IDENTITY_EXACT:
        return True
    # id_01 .. id_38 style (underscore + digits); also id_xx string variants
    if name.startswith("id_"):
        return True
    return False


def is_reserved_column(name: str) -> bool:
    """ID / target — never model features."""
    return name in {ID_COL, TARGET_COL}


def select_base_columns(columns: list[str] | tuple[str, ...]) -> list[str]:
    """Transaction-side model features: not identity, not ID/target."""
    return [c for c in columns if not is_reserved_column(c) and not is_identity_column(c)]


def select_identity_columns(columns: list[str] | tuple[str, ...]) -> list[str]:
    """Device / id_* / has_identity columns present in the frame."""
    return [c for c in columns if is_identity_column(c) and not is_reserved_column(c)]


def select_history_columns(columns: list[str] | tuple[str, ...]) -> list[str]:
    """History/aggregation group stub (Phase 2 YAGNI — empty until implemented)."""
    del columns  # unused; stub returns nothing
    return []
