from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from ieee_fraud.config import (
    DEFAULT_SEED,
    ID_COL,
    PROJECT_ROOT,
    TARGET_COL,
    TIME_COL,
)
from ieee_fraud.eval.metrics import binary_ranking_metrics
from ieee_fraud.features.registry import build_features
from ieee_fraud.models.baselines import fit_lgbm, fit_logreg, prior_positive_rate

MODEL_ARTIFACT_NAME = "model.joblib"
FEATURE_COLUMNS_NAME = "feature_columns.json"


def _resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _load_interim(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing interim table at {path.as_posix()}. "
            "Run prepare_data first (scripts/prepare_data.py) to create "
            "data/interim and data/splits."
        )
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    # try parquet then csv for extension-less paths
    if path.with_suffix(".parquet").is_file():
        return pd.read_parquet(path.with_suffix(".parquet"))
    if path.with_suffix(".csv").is_file():
        return pd.read_csv(path.with_suffix(".csv"))
    raise FileNotFoundError(
        f"Unsupported or missing interim file at {path.as_posix()}. "
        "Run prepare_data first."
    )


def _load_split_ids(splits_dir: Path, name: str) -> pd.Series:
    path = splits_dir / f"{name}_ids.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing split manifest {path.as_posix()}. "
            "Run prepare_data first to create data/splits "
            "(train_ids.csv, validation_ids.csv, test_ids.csv)."
        )
    ids = pd.read_csv(path)
    if ID_COL not in ids.columns:
        raise ValueError(f"Split file {path.as_posix()} must contain column {ID_COL}")
    return ids[ID_COL]


def _infer_feature_columns(
    df: pd.DataFrame,
    feature_exclude: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Return (all_feature_cols, num_cols, cat_cols). Never includes ID or target."""
    exclude = set(feature_exclude) | {ID_COL, TARGET_COL}
    feature_cols = [c for c in df.columns if c not in exclude]
    if ID_COL in feature_cols:
        feature_cols = [c for c in feature_cols if c != ID_COL]

    num_cols: list[str] = []
    cat_cols: list[str] = []
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)
    return feature_cols, num_cols, cat_cols


def _maybe_smoke(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    smoke: bool,
    smoke_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not smoke:
        return train_df, val_df
    # subsample after sort-by-time for speed (train and val independently)
    train_s = train_df.sort_values(TIME_COL).head(smoke_rows)
    # keep val proportional but at least a few rows when possible
    val_n = max(1, min(len(val_df), max(smoke_rows // 5, 50)))
    val_s = val_df.sort_values(TIME_COL).head(val_n)
    return train_s, val_s


def _predict_scores(model: Any, model_name: str, X: pd.DataFrame, prior: float | None) -> np.ndarray:
    if model_name == "prior":
        assert prior is not None
        return np.full(len(X), float(prior), dtype=float)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        # binary: column 1 is positive class
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return np.asarray(proba[:, 1], dtype=float)
        return np.asarray(proba).reshape(-1).astype(float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    raise TypeError(f"Model {type(model)!r} has no predict_proba/decision_function")


def _write_artifacts(
    run_dir: Path,
    config: dict[str, Any],
    metrics: dict[str, float],
    preds: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    preds.to_csv(run_dir / "oof_or_val_predictions.csv", index=False)
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def save_model_artifact(
    run_dir: Path,
    *,
    model: Any,
    model_name: str,
    feature_columns: list[str],
    cat_cols: list[str],
    num_cols: list[str],
    prior: float | None,
    feature_groups: list[str] | None,
    feature_exclude: list[str],
) -> Path:
    """Persist fitted model + scoring metadata under the run directory.

    Artifact is a joblib dict loadable by ``load_model_artifact`` / predict.
    Also writes ``feature_columns.json`` for human inspection without loading
    the full model blob.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if ID_COL in feature_columns or TARGET_COL in feature_columns:
        raise RuntimeError(
            f"{ID_COL}/{TARGET_COL} must never appear in saved feature_columns"
        )
    payload: dict[str, Any] = {
        "model": model,
        "model_name": model_name,
        "feature_columns": list(feature_columns),
        "cat_cols": list(cat_cols),
        "num_cols": list(num_cols),
        "prior": prior,
        "feature_groups": list(feature_groups) if feature_groups else None,
        "feature_exclude": list(feature_exclude),
    }
    model_path = run_dir / MODEL_ARTIFACT_NAME
    joblib.dump(payload, model_path)
    with open(run_dir / FEATURE_COLUMNS_NAME, "w", encoding="utf-8") as f:
        json.dump(list(feature_columns), f, indent=2)
    return model_path


def load_model_artifact(run_dir: Path | str) -> dict[str, Any]:
    """Load ``model.joblib`` written by ``run_experiment`` / ``save_model_artifact``."""
    run_dir = Path(run_dir)
    model_path = run_dir / MODEL_ARTIFACT_NAME
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing model artifact at {model_path.as_posix()}. "
            "Train first via scripts/train.py so outputs/runs/<run_id>/model.joblib exists."
        )
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict):
        raise ValueError(
            f"Model artifact must be a dict payload, got {type(artifact)!r} "
            f"at {model_path.as_posix()}"
        )
    required = {"model_name", "feature_columns"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(
            f"Model artifact missing keys {sorted(missing)} at {model_path.as_posix()}"
        )
    return artifact


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Run one baseline experiment; write artifacts under outputs/runs/<run_id>/."""
    run_id = config.get("run_id", "unnamed_run")
    model_name = str(config.get("model", "prior")).lower()
    seed = int(config.get("seed", DEFAULT_SEED))
    data_cfg = config.get("data") or {}
    feature_exclude = list(config.get("feature_exclude") or [ID_COL, TARGET_COL])
    # hard guarantee: never use TransactionID as a feature
    if ID_COL not in feature_exclude:
        feature_exclude = feature_exclude + [ID_COL]
    if TARGET_COL not in feature_exclude:
        feature_exclude = feature_exclude + [TARGET_COL]

    smoke = bool(config.get("smoke", False))
    smoke_rows = int(config.get("smoke_rows", 5000))

    interim_path = _resolve_path(data_cfg.get("interim_path", "data/interim/train_joined.parquet"))
    splits_dir = _resolve_path(data_cfg.get("splits_dir", "data/splits"))

    if not splits_dir.is_dir():
        raise FileNotFoundError(
            f"Missing splits directory at {splits_dir.as_posix()}. "
            "Run prepare_data first to create data/interim and data/splits."
        )

    df = _load_interim(interim_path)
    train_ids = set(_load_split_ids(splits_dir, "train").tolist())
    val_ids = set(_load_split_ids(splits_dir, "validation").tolist())

    if ID_COL not in df.columns:
        raise ValueError(f"Interim table missing {ID_COL}")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Interim table missing {TARGET_COL}")
    if TIME_COL not in df.columns:
        raise ValueError(f"Interim table missing {TIME_COL}")

    train_df = df[df[ID_COL].isin(train_ids)].copy()
    val_df = df[df[ID_COL].isin(val_ids)].copy()
    if train_df.empty:
        raise ValueError("Train split is empty after ID membership filter")
    if val_df.empty:
        raise ValueError("Validation split is empty after ID membership filter")

    train_df, val_df = _maybe_smoke(train_df, val_df, smoke=smoke, smoke_rows=smoke_rows)

    y_train = train_df[TARGET_COL].to_numpy()
    y_val = val_df[TARGET_COL].to_numpy()

    # Optional Phase 2 feature groups; when absent, keep Phase 1 all-columns behavior.
    feature_groups = config.get("feature_groups")
    if feature_groups:
        X_train = build_features(train_df, list(feature_groups))
        X_val = build_features(val_df, list(feature_groups))
        # Align val columns to train (missing identity cols → NaN for GBDT-native)
        for col in X_train.columns:
            if col not in X_val.columns:
                X_val[col] = pd.NA
        X_val = X_val[list(X_train.columns)]
        feature_cols, num_cols, cat_cols = _infer_feature_columns(
            X_train, feature_exclude=list(feature_exclude)
        )
        X_train = X_train[feature_cols]
        X_val = X_val[feature_cols]
    else:
        feature_cols, num_cols, cat_cols = _infer_feature_columns(train_df, feature_exclude)
        X_train = train_df[feature_cols]
        X_val = val_df[feature_cols]

    if ID_COL in feature_cols:
        raise RuntimeError(f"{ID_COL} must never appear in the feature matrix")
    if TARGET_COL in feature_cols:
        raise RuntimeError(f"{TARGET_COL} must never appear in the feature matrix")

    prior: float | None = None
    model: Any = None

    if model_name == "prior":
        prior = prior_positive_rate(y_train)
        model = None
    elif model_name == "logreg":
        model = fit_logreg(
            X_train,
            y_train,
            cat_cols=cat_cols,
            num_cols=num_cols,
            seed=seed,
        )
    elif model_name in {"lightgbm", "lgbm"}:
        lgbm_cfg = dict(config.get("lightgbm") or {})
        device = lgbm_cfg.pop("device", None)
        use_spw = bool(lgbm_cfg.pop("use_scale_pos_weight", False))
        if use_spw and "scale_pos_weight" not in lgbm_cfg:
            n_pos = float(np.sum(y_train == 1))
            n_neg = float(np.sum(y_train == 0))
            if n_pos > 0:
                lgbm_cfg["scale_pos_weight"] = n_neg / n_pos
        model = fit_lgbm(
            X_train,
            y_train,
            cat_cols=cat_cols,
            seed=seed,
            device=device,
            **lgbm_cfg,
        )
        # predict path needs same category dtypes as fit
        X_val = X_val.copy()
        for col in cat_cols:
            if col in X_val.columns:
                X_val[col] = X_val[col].astype("category")
    else:
        raise ValueError(f"Unknown model: {model_name!r} (expected prior|logreg|lightgbm)")

    scores = _predict_scores(model, model_name, X_val, prior=prior)
    metrics = binary_ranking_metrics(y_val, scores)

    # ranking metrics only — never Accuracy for selection
    metrics_out = {
        "roc_auc": float(metrics["roc_auc"]),
        "pr_auc": float(metrics["pr_auc"]),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_features": int(len(feature_cols)),
        "positive_rate_train": float(np.mean(y_train)),
        "positive_rate_val": float(np.mean(y_val)),
        "split": "time_ordered_validation",
        "model": model_name,
        "smoke": smoke,
    }

    outputs_dir = config.get("outputs_dir")
    if outputs_dir:
        run_dir = _resolve_path(outputs_dir) / run_id
    else:
        run_dir = PROJECT_ROOT / "outputs" / "runs" / run_id

    preds = pd.DataFrame(
        {
            ID_COL: val_df[ID_COL].to_numpy(),
            "y_true": y_val,
            "y_score": scores,
        }
    )

    metadata = {
        "run_id": run_id,
        "model": model_name,
        "seed": seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "interim_path": interim_path.as_posix(),
        "splits_dir": splits_dir.as_posix(),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_features": int(len(feature_cols)),
        "feature_exclude": feature_exclude,
        "feature_groups": list(feature_groups) if feature_groups else None,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "smoke": smoke,
        "smoke_rows": smoke_rows if smoke else None,
    }
    if prior is not None:
        metadata["prior_positive_rate"] = prior

    # config snapshot for the run dir (repo-relative paths preferred in dump)
    config_dump = dict(config)
    _write_artifacts(run_dir, config_dump, metrics_out, preds, metadata)
    model_path = save_model_artifact(
        run_dir,
        model=model,
        model_name=model_name,
        feature_columns=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        prior=prior,
        feature_groups=list(feature_groups) if feature_groups else None,
        feature_exclude=feature_exclude,
    )
    metadata["model_artifact"] = model_path.name
    # re-write metadata so model_artifact key is persisted
    with open(run_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "run_id": run_id,
        "run_dir": run_dir.as_posix(),
        "metrics": metrics_out,
        "feature_columns": feature_cols,
        "model": model_name,
        "model_path": model_path.as_posix(),
    }


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = _resolve_path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config not found: {cfg_path.as_posix()}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {cfg_path.as_posix()}")
    return cfg
