import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_prior_constant_score_between_0_and_1():
    y = np.array([0, 0, 0, 1])
    from ieee_fraud.models.baselines import prior_positive_rate

    assert prior_positive_rate(y) == 0.25


def test_fit_logreg_handles_pandas_string_dtype_with_pd_na():
    """Regression: sklearn SimpleImputer fails on pandas StringDtype / pd.NA.

    Real interim data uses structural_clean string dtype; object/None fixtures
    would not catch a revert of _PandasNAToObject in the cat pipeline.
    """
    from ieee_fraud.models.baselines import fit_logreg

    X = pd.DataFrame(
        {
            "amt": [10.0, 20.0, 30.0, 40.0],
            "product": pd.Series(["W", pd.NA, "C", "W"], dtype="string"),
        }
    )
    y = np.array([0, 1, 0, 1])

    pipe = fit_logreg(X, y, cat_cols=["product"], num_cols=["amt"], seed=0, max_iter=200)
    proba = pipe.predict_proba(X)[:, 1]

    assert proba.shape == (4,)
    assert np.isfinite(proba).all()
    assert np.all((proba >= 0.0) & (proba <= 1.0))


def test_run_experiment_missing_interim_clear_error(tmp_path: Path):
    from ieee_fraud.models.train_run import run_experiment

    config = {
        "run_id": "tmp_missing",
        "model": "prior",
        "seed": 42,
        "data": {
            "interim_path": str(tmp_path / "missing_train.parquet"),
            "splits_dir": str(tmp_path / "missing_splits"),
        },
        "feature_exclude": ["TransactionID", "isFraud"],
        "smoke": False,
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
    }
    with pytest.raises(FileNotFoundError, match="prepare_data|interim|splits"):
        run_experiment(config)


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
        }
    )
    # introduce a few NaNs for pipeline robustness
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
        "run_id": "tmp_prior_synth",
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


def test_run_experiment_prior_writes_metrics_without_transaction_id(tmp_path: Path):
    from ieee_fraud.models.train_run import run_experiment

    config = _write_synthetic_interim_and_splits(tmp_path)
    result = run_experiment(config)

    assert "roc_auc" in result["metrics"]
    assert "pr_auc" in result["metrics"]
    assert "accuracy" not in {k.lower() for k in result["metrics"]}
    assert "TransactionID" not in result.get("feature_columns", [])

    run_dir = Path(result["run_dir"])
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "oof_or_val_predictions.csv").is_file()
    assert (run_dir / "run_metadata.json").is_file()

    with open(run_dir / "metrics.json") as f:
        metrics = json.load(f)
    assert set(metrics) >= {"roc_auc", "pr_auc"}
