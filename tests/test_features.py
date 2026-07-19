"""Feature registry: prediction-time safe column selection by group."""

import pandas as pd
import pytest


def test_build_features_drops_id_and_target():
    df = pd.DataFrame(
        {
            "TransactionID": [1],
            "isFraud": [0],
            "TransactionAmt": [10.0],
            "has_identity": [True],
        }
    )
    from ieee_fraud.features.registry import build_features

    X = build_features(df, feature_groups=["base"])
    assert "TransactionID" not in X.columns
    assert "isFraud" not in X.columns


def test_identity_group_includes_identity_cols_base_excludes_them():
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2],
            "isFraud": [0, 1],
            "TransactionDT": [100, 200],
            "TransactionAmt": [10.0, 20.0],
            "ProductCD": ["W", "C"],
            "id_01": [-5.0, None],
            "DeviceType": ["mobile", "desktop"],
            "has_identity": [True, False],
        }
    )
    from ieee_fraud.features.registry import build_features

    X_base = build_features(df, feature_groups=["base"])
    assert "TransactionAmt" in X_base.columns
    assert "ProductCD" in X_base.columns
    assert "TransactionDT" in X_base.columns
    assert "has_identity" not in X_base.columns
    assert "DeviceType" not in X_base.columns
    assert "id_01" not in X_base.columns
    assert "TransactionID" not in X_base.columns
    assert "isFraud" not in X_base.columns

    X_id = build_features(df, feature_groups=["identity"])
    assert "has_identity" in X_id.columns
    assert "DeviceType" in X_id.columns
    assert "id_01" in X_id.columns
    assert "TransactionAmt" not in X_id.columns
    assert "TransactionID" not in X_id.columns
    assert "isFraud" not in X_id.columns

    X_both = build_features(df, feature_groups=["base", "identity"])
    assert "TransactionAmt" in X_both.columns
    assert "has_identity" in X_both.columns
    assert "DeviceType" in X_both.columns
    assert "TransactionID" not in X_both.columns
    assert "isFraud" not in X_both.columns


def test_build_features_unknown_group_raises():
    df = pd.DataFrame({"TransactionAmt": [1.0]})
    from ieee_fraud.features.registry import build_features

    with pytest.raises(ValueError, match="Unknown feature group"):
        build_features(df, feature_groups=["not_a_real_group"])


def test_run_experiment_respects_feature_groups(tmp_path):
    """When feature_groups is set, only those group columns enter the matrix."""
    import numpy as np
    from ieee_fraud.models.train_run import run_experiment

    n = 40
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n) * 10,
            "isFraud": rng.integers(0, 2, size=n),
            "TransactionAmt": rng.normal(100, 20, size=n),
            "ProductCD": rng.choice(["W", "C"], size=n),
            "id_01": rng.normal(0, 1, size=n),
            "DeviceType": rng.choice(["mobile", "desktop"], size=n),
            "has_identity": rng.choice([True, False], size=n),
        }
    )
    interim = tmp_path / "interim" / "train_joined.parquet"
    interim.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim, index=False)

    splits = tmp_path / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[:28]}).to_csv(
        splits / "train_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[28:34]}).to_csv(
        splits / "validation_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[34:]}).to_csv(
        splits / "test_ids.csv", index=False
    )

    config = {
        "run_id": "tmp_feat_groups",
        "model": "prior",
        "seed": 42,
        "data": {
            "interim_path": str(interim),
            "splits_dir": str(splits),
        },
        "feature_groups": ["base"],
        "feature_exclude": ["TransactionID", "isFraud"],
        "smoke": False,
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
    }
    result = run_experiment(config)
    cols = set(result["feature_columns"])
    assert "TransactionID" not in cols
    assert "isFraud" not in cols
    assert "TransactionAmt" in cols
    assert "ProductCD" in cols
    assert "TransactionDT" in cols
    # identity-only columns excluded when groups=["base"]
    assert "id_01" not in cols
    assert "DeviceType" not in cols
    assert "has_identity" not in cols
