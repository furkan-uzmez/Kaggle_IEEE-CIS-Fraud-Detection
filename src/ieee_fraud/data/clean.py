from __future__ import annotations

import pandas as pd


def structural_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, pre-split safe cleaning only. No learned imputation."""
    out = df.copy()
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype("string").str.strip()
    return out


def drop_constant_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    keep = []
    for c in df.columns:
        if c in exclude:
            keep.append(c)
            continue
        if df[c].nunique(dropna=False) > 1:
            keep.append(c)
    return df[keep]
