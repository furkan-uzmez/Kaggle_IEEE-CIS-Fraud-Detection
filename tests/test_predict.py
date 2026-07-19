"""TDD: model artifact persistence + competition-test predict/submission."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


def _write_synthetic_interim_and_splits(root: Path) -> dict:
    """Tiny time-ordered synthetic table + ID split manifests for unit tests."""
    n = 40
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n) * 10,
            "isFraud": rng.integers(0, 2, size=n),
            "TransactionAmt": rng.normal(100, 20, size=n),
            "ProductCD": rng.choice(["W", "C", "H"], size=n),
            "card1": rng.integers(1000, 2000, size=n).astype(float),
            "id_01": rng.normal(0, 1, size=n),
            "DeviceType": rng.choice(["mobile", "desktop", None], size=n),
            "has_identity": rng.choice([True, False], size=n),
        }
    )
    df.loc[0, "TransactionAmt"] = np.nan
    df.loc[1, "ProductCD"] = None

    interim = root / "interim" / "train_joined.parquet"
    interim.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim, index=False)

    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    train_ids = df["TransactionID"].iloc[:28]
    val_ids = df["TransactionID"].iloc[28:34]
    test_ids = df["TransactionID"].iloc[34:]
    pd.DataFrame({"TransactionID": train_ids}).to_csv(splits / "train_ids.csv", index=False)
    pd.DataFrame({"TransactionID": val_ids}).to_csv(splits / "validation_ids.csv", index=False)
    pd.DataFrame({"TransactionID": test_ids}).to_csv(splits / "test_ids.csv", index=False)

    return {
        "run_id": "tmp_synth_model",
        "model": "prior",
        "seed": 42,
        "data": {
            "interim_path": str(interim),
            "splits_dir": str(splits),
        },
        "feature_exclude": ["TransactionID", "isFraud"],
        "smoke": False,
        "outputs_dir": str(root / "outputs" / "runs"),
    }


def _write_synthetic_competition_test(raw_dir: Path, n: int = 12) -> None:
    """Write tiny test_transaction + test_identity with Kaggle id- dash naming."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    txn = pd.DataFrame(
        {
            "TransactionID": np.arange(1000, 1000 + n),
            "TransactionDT": np.arange(n) * 5 + 10_000,
            "TransactionAmt": rng.normal(50, 10, size=n),
            "ProductCD": rng.choice(["W", "C"], size=n),
            "card1": rng.integers(1000, 2000, size=n).astype(float),
        }
    )
    # half of rows have identity; use dash column names like real test_identity
    id_n = n // 2
    identity = pd.DataFrame(
        {
            "TransactionID": txn["TransactionID"].iloc[:id_n].to_numpy(),
            "id-01": rng.normal(0, 1, size=id_n),
            "DeviceType": rng.choice(["mobile", "desktop"], size=id_n),
        }
    )
    txn.to_csv(raw_dir / "test_transaction.csv", index=False)
    identity.to_csv(raw_dir / "test_identity.csv", index=False)


@pytest.mark.parametrize("model_name", ["prior", "logreg", "lightgbm"])
def test_run_experiment_saves_loadable_model_artifact(tmp_path: Path, model_name: str):
    from ieee_fraud.models.train_run import run_experiment

    config = _write_synthetic_interim_and_splits(tmp_path)
    config["run_id"] = f"tmp_{model_name}_artifact"
    config["model"] = model_name
    if model_name == "lightgbm":
        config["lightgbm"] = {
            "n_estimators": 5,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "verbosity": -1,
        }

    result = run_experiment(config)
    run_dir = Path(result["run_dir"])

    model_path = run_dir / "model.joblib"
    assert model_path.is_file(), "run_experiment must persist model.joblib"

    feat_path = run_dir / "feature_columns.json"
    assert feat_path.is_file(), "run_experiment must persist feature_columns.json"

    artifact = joblib.load(model_path)
    assert isinstance(artifact, dict)
    assert artifact.get("model_name") == model_name
    assert "feature_columns" in artifact
    assert "TransactionID" not in artifact["feature_columns"]
    assert "isFraud" not in artifact["feature_columns"]
    assert "cat_cols" in artifact
    assert "num_cols" in artifact

    if model_name == "prior":
        assert artifact.get("prior") is not None
        assert 0.0 <= float(artifact["prior"]) <= 1.0
    else:
        model = artifact.get("model")
        assert model is not None
        assert hasattr(model, "predict_proba")


def test_predict_missing_model_artifact_clear_error(tmp_path: Path):
    from ieee_fraud.models.predict_run import run_predict

    raw = tmp_path / "raw"
    _write_synthetic_competition_test(raw)
    config = {
        "run_id": "does_not_exist",
        "model": "prior",
        "data": {"raw_dir": str(raw)},
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
        "submission_path": str(tmp_path / "outputs" / "submission.csv"),
    }
    with pytest.raises(FileNotFoundError, match="model|artifact|run"):
        run_predict(config)


def test_predict_missing_test_csv_clear_error(tmp_path: Path):
    from ieee_fraud.models.predict_run import run_predict
    from ieee_fraud.models.train_run import run_experiment

    config = _write_synthetic_interim_and_splits(tmp_path)
    config["model"] = "prior"
    config["run_id"] = "tmp_prior_for_missing_test"
    result = run_experiment(config)

    # raw dir without test CSVs
    raw = tmp_path / "empty_raw"
    raw.mkdir()
    pred_config = {
        "run_id": config["run_id"],
        "model": "prior",
        "data": {"raw_dir": str(raw)},
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
        "submission_path": str(tmp_path / "outputs" / "submission.csv"),
        "run_dir": result["run_dir"],
    }
    with pytest.raises(FileNotFoundError, match="test_transaction|test_identity|raw"):
        run_predict(pred_config)


@pytest.mark.parametrize("model_name", ["prior", "logreg", "lightgbm"])
def test_predict_writes_submission_schema_no_nan_rowcount(tmp_path: Path, model_name: str):
    from ieee_fraud.models.predict_run import run_predict
    from ieee_fraud.models.train_run import run_experiment

    config = _write_synthetic_interim_and_splits(tmp_path)
    config["run_id"] = f"tmp_pred_{model_name}"
    config["model"] = model_name
    config["feature_groups"] = ["base", "identity"]
    if model_name == "lightgbm":
        config["lightgbm"] = {
            "n_estimators": 5,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "verbosity": -1,
        }

    result = run_experiment(config)
    raw = tmp_path / "raw"
    n_test = 12
    _write_synthetic_competition_test(raw, n=n_test)

    submission_path = tmp_path / "outputs" / "submission.csv"
    pred_config = {
        "run_id": config["run_id"],
        "model": model_name,
        "feature_groups": ["base", "identity"],
        "feature_exclude": ["TransactionID", "isFraud"],
        "data": {"raw_dir": str(raw)},
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
        "submission_path": str(submission_path),
        "run_dir": result["run_dir"],
    }
    out = run_predict(pred_config)

    assert Path(out["submission_path"]).is_file()
    sub = pd.read_csv(submission_path)
    assert list(sub.columns) == ["TransactionID", "isFraud"]
    assert len(sub) == n_test
    assert sub["isFraud"].notna().all()
    assert np.isfinite(sub["isFraud"].to_numpy(dtype=float)).all()
    assert sub["TransactionID"].is_unique
    # scores should be probabilities in [0, 1] for these models
    assert float(sub["isFraud"].min()) >= 0.0
    assert float(sub["isFraud"].max()) <= 1.0
