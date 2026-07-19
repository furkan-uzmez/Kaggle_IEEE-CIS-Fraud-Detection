"""Unit tests for HPO random search, multi-seed aggregation, and train --seed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ieee_fraud.config import PROJECT_ROOT


EXPECTED_SEARCH_KEYS = {
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "feature_fraction",
}


def test_sample_search_space_keys_and_bounds():
    from ieee_fraud.models.hpo import sample_search_space

    space = {
        "learning_rate": {"type": "loguniform", "low": 0.01, "high": 0.2},
        "num_leaves": {"type": "int", "low": 16, "high": 128},
        "min_child_samples": {"type": "int", "low": 10, "high": 100},
        "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
    }
    rng = np.random.default_rng(0)
    params = sample_search_space(space, rng)

    assert set(params.keys()) == EXPECTED_SEARCH_KEYS
    assert 0.01 <= params["learning_rate"] <= 0.2
    assert 16 <= params["num_leaves"] <= 128
    assert isinstance(params["num_leaves"], (int, np.integer))
    assert 10 <= params["min_child_samples"] <= 100
    assert 0.5 <= params["feature_fraction"] <= 1.0


def test_sample_search_space_is_deterministic_with_seed():
    from ieee_fraud.models.hpo import sample_search_space

    space = {
        "learning_rate": {"type": "loguniform", "low": 0.01, "high": 0.2},
        "num_leaves": {"type": "int", "low": 16, "high": 128},
        "min_child_samples": {"type": "int", "low": 10, "high": 100},
        "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
    }
    a = sample_search_space(space, np.random.default_rng(123))
    b = sample_search_space(space, np.random.default_rng(123))
    assert a == b


def test_multi_seed_aggregation_mean_std():
    from ieee_fraud.models.hpo import aggregate_multi_seed

    rows = [
        {"seed": 42, "roc_auc": 0.80, "pr_auc": 0.40},
        {"seed": 43, "roc_auc": 0.90, "pr_auc": 0.50},
        {"seed": 44, "roc_auc": 0.85, "pr_auc": 0.45},
    ]
    summary = aggregate_multi_seed(rows)

    assert summary["n_seeds"] == 3
    assert summary["seeds"] == [42, 43, 44]
    assert abs(summary["roc_auc_mean"] - 0.85) < 1e-9
    assert abs(summary["roc_auc_std"] - float(np.std([0.80, 0.90, 0.85], ddof=0))) < 1e-9
    assert abs(summary["pr_auc_mean"] - 0.45) < 1e-9
    assert "roc_auc_std" in summary and "pr_auc_std" in summary


def test_run_hpo_missing_data_clear_error(tmp_path: Path):
    from ieee_fraud.models.hpo import run_hpo_study

    cfg = {
        "study_name": "missing_data_study",
        "n_trials": 2,
        "seed": 0,
        "smoke": True,
        "smoke_rows": 100,
        "multi_seed": [42],
        "data": {
            "interim_path": str(tmp_path / "nope.parquet"),
            "splits_dir": str(tmp_path / "no_splits"),
        },
        "feature_exclude": ["TransactionID", "isFraud"],
        "lightgbm_fixed": {"n_estimators": 5},
        "search_space": {
            "learning_rate": {"type": "float", "low": 0.05, "high": 0.05},
            "num_leaves": {"type": "int", "low": 8, "high": 8},
            "min_child_samples": {"type": "int", "low": 5, "high": 5},
            "feature_fraction": {"type": "float", "low": 1.0, "high": 1.0},
        },
        "outputs_dir": str(tmp_path / "hpo"),
    }
    with pytest.raises(FileNotFoundError, match="prepare_data|interim|splits|Missing"):
        run_hpo_study(cfg)


def _write_synthetic_hpo_data(root: Path) -> dict:
    """Tiny time-ordered table + splits for fast HPO unit tests."""
    n = 60
    rng = np.random.default_rng(1)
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
    interim = root / "interim" / "train_joined.parquet"
    interim.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim, index=False)

    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[:40]}).to_csv(
        splits / "train_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[40:50]}).to_csv(
        splits / "validation_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[50:]}).to_csv(
        splits / "test_ids.csv", index=False
    )

    return {
        "study_name": "unit_synth_hpo",
        "n_trials": 2,
        "seed": 7,
        "smoke": False,
        "smoke_rows": 100,
        "multi_seed": [42, 43],
        "data": {
            "interim_path": str(interim),
            "splits_dir": str(splits),
        },
        "feature_exclude": ["TransactionID", "isFraud"],
        "lightgbm_fixed": {
            "n_estimators": 8,
            "verbosity": -1,
        },
        "search_space": {
            "learning_rate": {"type": "float", "low": 0.05, "high": 0.1},
            "num_leaves": {"type": "int", "low": 8, "high": 16},
            "min_child_samples": {"type": "int", "low": 5, "high": 15},
            "feature_fraction": {"type": "float", "low": 0.8, "high": 1.0},
        },
        "outputs_dir": str(root / "hpo"),
    }


def test_run_hpo_study_writes_artifacts_on_synthetic(tmp_path: Path):
    from ieee_fraud.models.hpo import run_hpo_study

    cfg = _write_synthetic_hpo_data(tmp_path)
    result = run_hpo_study(cfg)

    study_dir = Path(result["study_dir"])
    assert study_dir.is_dir()
    assert (study_dir / "best_params.yaml").is_file()
    trials_csv = study_dir / "trials.csv"
    trials_parquet = study_dir / "trials.parquet"
    assert trials_csv.is_file() or trials_parquet.is_file()
    assert (study_dir / "study_summary.json").is_file()
    assert (study_dir / "multi_seed.json").is_file()

    with open(study_dir / "best_params.yaml", encoding="utf-8") as f:
        best = yaml.safe_load(f)
    assert EXPECTED_SEARCH_KEYS.issubset(set(best.keys()))

    with open(study_dir / "study_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["n_trials"] == 2
    assert summary["study_name"] == "unit_synth_hpo"
    assert "best_roc_auc" in summary
    assert "best_pr_auc" in summary
    assert "accuracy" not in {k.lower() for k in summary}

    with open(study_dir / "multi_seed.json", encoding="utf-8") as f:
        ms = json.load(f)
    assert ms["n_seeds"] == 2
    assert "roc_auc_mean" in ms and "roc_auc_std" in ms


def test_train_cli_seed_override(tmp_path: Path):
    """train.py --seed must override config seed (smoke via help/parse or real run)."""
    # Build minimal synthetic experiment and invoke train.py with --seed
    n = 40
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1),
            "TransactionDT": np.arange(n) * 10,
            "isFraud": rng.integers(0, 2, size=n),
            "TransactionAmt": rng.normal(100, 20, size=n),
            "ProductCD": rng.choice(["W", "C"], size=n),
        }
    )
    interim = tmp_path / "interim" / "train_joined.parquet"
    interim.parent.mkdir(parents=True)
    df.to_parquet(interim, index=False)
    splits = tmp_path / "splits"
    splits.mkdir()
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[:28]}).to_csv(
        splits / "train_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[28:34]}).to_csv(
        splits / "validation_ids.csv", index=False
    )
    pd.DataFrame({"TransactionID": df["TransactionID"].iloc[34:]}).to_csv(
        splits / "test_ids.csv", index=False
    )

    cfg_path = tmp_path / "exp.yaml"
    cfg = {
        "run_id": "seed_override_test",
        "model": "prior",
        "seed": 1,
        "data": {
            "interim_path": str(interim),
            "splits_dir": str(splits),
        },
        "feature_exclude": ["TransactionID", "isFraud"],
        "smoke": False,
        "outputs_dir": str(tmp_path / "outputs" / "runs"),
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    train_script = PROJECT_ROOT / "scripts" / "train.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(train_script),
            "--config",
            str(cfg_path),
            "--seed",
            "99",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    meta_path = tmp_path / "outputs" / "runs" / "seed_override_test" / "run_metadata.json"
    assert meta_path.is_file()
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["seed"] == 99
