from __future__ import annotations

from pathlib import Path

import pandas as pd

from ieee_fraud.config import ID_COL, TIME_COL


def time_ordered_split(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    id_col: str = ID_COL,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[str, pd.Series]:
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    ordered = df.sort_values(time_col).reset_index(drop=True)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = ordered.iloc[:n_train][id_col].reset_index(drop=True)
    val = ordered.iloc[n_train : n_train + n_val][id_col].reset_index(drop=True)
    test = ordered.iloc[n_train + n_val :][id_col].reset_index(drop=True)
    parts = {"train": train, "validation": val, "test": test}
    assert_no_id_overlap(parts)
    return parts


def assert_no_id_overlap(parts: dict[str, pd.Series]) -> None:
    seen: set = set()
    for name, ids in parts.items():
        s = set(ids.tolist())
        if seen & s:
            raise AssertionError(f"ID overlap involving split {name}: {seen & s}")
        seen |= s


def save_split_ids(parts: dict[str, pd.Series], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in parts.items():
        path = out_dir / f"{name}_ids.csv"
        pd.DataFrame({ID_COL: ids}).to_csv(path, index=False)
