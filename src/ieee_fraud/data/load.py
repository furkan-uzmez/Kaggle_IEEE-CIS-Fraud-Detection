from __future__ import annotations

from pathlib import Path

import pandas as pd

from ieee_fraud.config import ID_COL


def load_transaction(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_identity(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def join_transaction_identity(
    transaction: pd.DataFrame,
    identity: pd.DataFrame,
    on: str = ID_COL,
) -> pd.DataFrame:
    return transaction.merge(identity, on=on, how="left")


def add_identity_coverage_flag(
    df: pd.DataFrame,
    identity_cols: list[str],
    flag_col: str = "has_identity",
) -> pd.DataFrame:
    out = df.copy()
    present = [c for c in identity_cols if c in out.columns]
    if not present:
        out[flag_col] = False
        return out
    out[flag_col] = out[present].notna().any(axis=1)
    return out
