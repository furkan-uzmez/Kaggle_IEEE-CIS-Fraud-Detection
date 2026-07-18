#!/usr/bin/env python3
"""Prepare interim joined train table and time-ordered split ID manifests.

Expects competition CSVs under data/raw/ (not data/ieee-fraud-detection/):
  - data/raw/train_transaction.csv
  - data/raw/train_identity.csv

Place files there before running (Phase 1: strict data/raw only).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ieee_fraud.config import (
    DATA_INTERIM,
    DATA_RAW,
    DATA_SPLITS,
    ID_COL,
    PROJECT_ROOT,
    TARGET_COL,
    TIME_COL,
)
from ieee_fraud.data.clean import structural_clean
from ieee_fraud.data.load import (
    add_identity_coverage_flag,
    join_transaction_identity,
    load_identity,
    load_transaction,
)
from ieee_fraud.data.split import save_split_ids, time_ordered_split
from ieee_fraud.data.validate import validate_required_columns


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _require_raw_csvs() -> tuple[Path, Path]:
    txn_path = DATA_RAW / "train_transaction.csv"
    id_path = DATA_RAW / "train_identity.csv"
    missing = [p for p in (txn_path, id_path) if not p.is_file()]
    if missing:
        rels = ", ".join(_rel(p) for p in missing)
        raise FileNotFoundError(
            "Missing required raw CSVs under data/raw/. "
            f"Expected files: {_rel(txn_path)}, {_rel(id_path)}. "
            f"Missing: {rels}. "
            "Place competition train CSVs in data/raw/ before running prepare_data."
        )
    return txn_path, id_path


def _identity_feature_cols(identity: pd.DataFrame) -> list[str]:
    """Identity feature columns used for has_identity (exclude join key)."""
    return [c for c in identity.columns if c != ID_COL]


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Optional memory reduction: float64→float32, int64→int32. No imputation."""
    out = df.copy()
    float64_cols = out.select_dtypes(include=["float64"]).columns
    int64_cols = out.select_dtypes(include=["int64"]).columns
    out[float64_cols] = out[float64_cols].astype("float32")
    out[int64_cols] = out[int64_cols].astype("int32")
    return out


def _write_joined(df: pd.DataFrame, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = out_path.with_suffix(".parquet")
    try:
        df.to_parquet(parquet_path, index=False)
        return parquet_path
    except Exception as exc:  # noqa: BLE001 — fallback to csv is intentional
        csv_path = out_path.with_suffix(".csv")
        print(
            f"parquet write failed ({type(exc).__name__}: {exc}); writing csv instead",
            file=sys.stderr,
        )
        df.to_csv(csv_path, index=False)
        return csv_path


def prepare_data(
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    downcast: bool = True,
) -> None:
    txn_path, id_path = _require_raw_csvs()

    transaction = load_transaction(txn_path)
    identity = load_identity(id_path)
    validate_required_columns(transaction, [ID_COL, TIME_COL, TARGET_COL])
    validate_required_columns(identity, [ID_COL])

    joined = join_transaction_identity(transaction, identity)
    identity_cols = _identity_feature_cols(identity)
    joined = add_identity_coverage_flag(joined, identity_cols=identity_cols)
    joined = structural_clean(joined)
    if downcast:
        joined = _downcast(joined)

    joined_path = _write_joined(joined, DATA_INTERIM / "train_joined")
    print(f"joined: {_rel(joined_path)} rows={len(joined)}")

    parts = time_ordered_split(
        joined,
        time_col=TIME_COL,
        id_col=ID_COL,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
    )
    save_split_ids(parts, DATA_SPLITS)
    for name, ids in parts.items():
        split_path = DATA_SPLITS / f"{name}_ids.csv"
        print(f"split {name}: {_rel(split_path)} rows={len(ids)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Join train tables, write interim parquet, emit time-ordered split IDs."
    )
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument(
        "--no-downcast",
        action="store_true",
        help="Skip float64→float32 / int64→int32 downcast",
    )
    args = parser.parse_args(argv)
    try:
        prepare_data(
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            downcast=not args.no_downcast,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
