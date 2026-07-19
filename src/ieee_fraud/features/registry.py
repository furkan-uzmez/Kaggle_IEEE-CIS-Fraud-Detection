"""Feature group registry: build prediction-time safe feature matrices."""

from __future__ import annotations

import pandas as pd

from ieee_fraud.config import ID_COL, TARGET_COL
from ieee_fraud.features.base import (
    select_base_columns,
    select_history_columns,
    select_identity_columns,
)

_GROUP_SELECTORS = {
    "base": select_base_columns,
    "identity": select_identity_columns,
    "history": select_history_columns,
}


def build_features(df: pd.DataFrame, feature_groups: list[str]) -> pd.DataFrame:
    """Prediction-time safe feature selection/construction.

    Always drops TransactionID and isFraud if present.

    Groups:
      - "base": transaction-side model features (not identity cols, not ID/target)
      - "identity": device/id_* cols + has_identity when present
      - "history": stub (empty) for future time-safe aggregations
    """
    if not feature_groups:
        raise ValueError("feature_groups must be a non-empty list of group names")

    columns = list(df.columns)
    selected: list[str] = []
    seen: set[str] = set()

    for group in feature_groups:
        if group not in _GROUP_SELECTORS:
            known = ", ".join(sorted(_GROUP_SELECTORS))
            raise ValueError(f"Unknown feature group: {group!r} (known: {known})")
        for col in _GROUP_SELECTORS[group](columns):
            if col not in seen:
                seen.add(col)
                selected.append(col)

    # Hard guarantee: never return ID or target even if a selector errs
    selected = [c for c in selected if c not in {ID_COL, TARGET_COL} and c in df.columns]
    return df[selected].copy()
