"""Competition-test scoring: load trained artifact → submission.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ieee_fraud.config import (
    DATA_RAW,
    ID_COL,
    OUTPUTS,
    PROJECT_ROOT,
    TARGET_COL,
)
from ieee_fraud.data.clean import structural_clean
from ieee_fraud.data.load import (
    add_identity_coverage_flag,
    join_transaction_identity,
    load_identity,
    load_transaction,
)
from ieee_fraud.features.registry import build_features
from ieee_fraud.models.train_run import (
    MODEL_ARTIFACT_NAME,
    _predict_scores,
    _resolve_path,
    load_model_artifact,
)


def _rel_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _normalize_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map Kaggle test ``id-XX`` names to train-style ``id_XX``."""
    rename = {c: c.replace("-", "_") for c in df.columns if c.startswith("id-")}
    if not rename:
        return df
    return df.rename(columns=rename)


def _require_test_csvs(raw_dir: Path) -> tuple[Path, Path]:
    txn_path = raw_dir / "test_transaction.csv"
    id_path = raw_dir / "test_identity.csv"
    missing = [p for p in (txn_path, id_path) if not p.is_file()]
    if missing:
        rels = ", ".join(_rel_display(p) for p in missing)
        raise FileNotFoundError(
            "Missing competition test CSVs under raw data directory. "
            f"Expected test_transaction.csv and test_identity.csv. "
            f"Missing: {rels}."
        )
    return txn_path, id_path


def _resolve_run_dir(config: dict[str, Any]) -> Path:
    if config.get("run_dir"):
        return _resolve_path(config["run_dir"])
    run_id = config.get("run_id")
    if not run_id:
        raise ValueError("predict requires config run_id or run_dir")
    outputs_dir = config.get("outputs_dir")
    if outputs_dir:
        return _resolve_path(outputs_dir) / str(run_id)
    return PROJECT_ROOT / "outputs" / "runs" / str(run_id)


def _build_test_feature_matrix(
    test_df: pd.DataFrame,
    artifact: dict[str, Any],
    config: dict[str, Any],
) -> pd.DataFrame:
    feature_groups = artifact.get("feature_groups") or config.get("feature_groups")
    feature_cols = list(artifact["feature_columns"])
    feature_exclude = list(
        artifact.get("feature_exclude")
        or config.get("feature_exclude")
        or [ID_COL, TARGET_COL]
    )
    if ID_COL not in feature_exclude:
        feature_exclude = feature_exclude + [ID_COL]
    if TARGET_COL not in feature_exclude:
        feature_exclude = feature_exclude + [TARGET_COL]

    if feature_groups:
        X = build_features(test_df, list(feature_groups))
    else:
        # Phase-1 style: all non-excluded columns present on the frame
        cols = [c for c in test_df.columns if c not in set(feature_exclude)]
        X = test_df[cols].copy()

    # Align to training feature list (missing → NaN for GBDT-native / logreg impute)
    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan
    X = X[feature_cols]

    if ID_COL in X.columns or TARGET_COL in X.columns:
        raise RuntimeError(f"{ID_COL}/{TARGET_COL} must never appear in predict features")
    return X


def prepare_competition_test_frame(raw_dir: Path) -> pd.DataFrame:
    """Load test transaction + identity, join, coverage flag, structural clean."""
    txn_path, id_path = _require_test_csvs(raw_dir)
    transaction = load_transaction(txn_path)
    identity = load_identity(id_path)
    identity = _normalize_identity_columns(identity)

    if ID_COL not in transaction.columns:
        raise ValueError(f"test_transaction missing {ID_COL}")
    if ID_COL not in identity.columns:
        raise ValueError(f"test_identity missing {ID_COL}")

    identity_cols = [c for c in identity.columns if c != ID_COL]
    joined = join_transaction_identity(transaction, identity)
    joined = add_identity_coverage_flag(joined, identity_cols=identity_cols)
    joined = structural_clean(joined)
    return joined


def run_predict(config: dict[str, Any]) -> dict[str, Any]:
    """Score competition test with a trained run artifact; write submission.csv.

    Does **not** compute metrics on competition test (labels unavailable).
    """
    data_cfg = config.get("data") or {}
    raw_dir = _resolve_path(data_cfg.get("raw_dir", DATA_RAW))
    run_dir = _resolve_run_dir(config)

    if not (run_dir / MODEL_ARTIFACT_NAME).is_file():
        raise FileNotFoundError(
            f"Missing model artifact at {(run_dir / MODEL_ARTIFACT_NAME).as_posix()}. "
            "Train first via scripts/train.py so the run directory contains model.joblib."
        )

    artifact = load_model_artifact(run_dir)
    model_name = str(artifact.get("model_name") or config.get("model") or "prior").lower()
    model = artifact.get("model")
    prior = artifact.get("prior")
    cat_cols = list(artifact.get("cat_cols") or [])

    test_df = prepare_competition_test_frame(raw_dir)
    n_test = len(test_df)
    if n_test == 0:
        raise ValueError("Competition test frame is empty after load/join")

    transaction_ids = test_df[ID_COL].to_numpy()
    X = _build_test_feature_matrix(test_df, artifact, config)

    if model_name in {"lightgbm", "lgbm"}:
        X = X.copy()
        for col in cat_cols:
            if col in X.columns:
                X[col] = X[col].astype("category")

    scores = _predict_scores(model, model_name, X, prior=prior)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != n_test:
        raise RuntimeError(
            f"Prediction length {len(scores)} != test row count {n_test}"
        )
    if not np.isfinite(scores).all():
        n_bad = int(np.sum(~np.isfinite(scores)))
        raise ValueError(f"Predictions contain {n_bad} non-finite values (NaN/Inf)")

    submission = pd.DataFrame({ID_COL: transaction_ids, TARGET_COL: scores})
    if list(submission.columns) != [ID_COL, TARGET_COL]:
        raise RuntimeError("Submission schema must be TransactionID,isFraud")
    if submission[TARGET_COL].isna().any():
        raise ValueError("Submission isFraud column contains NaN")
    if len(submission) != n_test:
        raise RuntimeError("Submission row count mismatch vs test transactions")

    if config.get("submission_path"):
        submission_path = _resolve_path(config["submission_path"])
    else:
        submission_path = OUTPUTS / "submission.csv"
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(submission_path, index=False)

    return {
        "run_id": config.get("run_id"),
        "run_dir": run_dir.as_posix(),
        "submission_path": submission_path.as_posix(),
        "n_test": int(n_test),
        "n_features": int(X.shape[1]),
        "model": model_name,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
    }
