"""Hyperparameter optimization: random search + multi-seed finalist evaluation.

Outer validation uses fixed time-based manifests (train/validation only).
Objective: maximize validation ROC-AUC; always log PR-AUC.
No Optuna dependency — pure NumPy random search (YAGNI).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ieee_fraud.config import ID_COL, PROJECT_ROOT, TARGET_COL
from ieee_fraud.models.train_run import run_experiment


def _resolve_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def sample_search_space(
    space: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Draw one random configuration from a YAML-style search space.

    Supported types per key:
      - loguniform: {type, low, high}  — continuous on log scale
      - float|uniform: {type, low, high}
      - int: {type, low, high}  — inclusive integers
      - choice: {type, choices: [...]}
    """
    if not space:
        raise ValueError("search_space must be a non-empty mapping")

    params: dict[str, Any] = {}
    for name, spec in space.items():
        if not isinstance(spec, dict):
            raise ValueError(f"search_space[{name!r}] must be a mapping with type/bounds")
        kind = str(spec.get("type", "float")).lower()

        if kind == "loguniform":
            low = float(spec["low"])
            high = float(spec["high"])
            if low <= 0 or high <= 0:
                raise ValueError(f"{name}: loguniform requires low/high > 0")
            if high < low:
                raise ValueError(f"{name}: high must be >= low")
            params[name] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        elif kind in {"float", "uniform"}:
            low = float(spec["low"])
            high = float(spec["high"])
            if high < low:
                raise ValueError(f"{name}: high must be >= low")
            params[name] = float(rng.uniform(low, high))
        elif kind == "int":
            low = int(spec["low"])
            high = int(spec["high"])
            if high < low:
                raise ValueError(f"{name}: high must be >= low")
            params[name] = int(rng.integers(low, high + 1))
        elif kind == "choice":
            choices = list(spec.get("choices") or [])
            if not choices:
                raise ValueError(f"{name}: choice requires non-empty choices")
            idx = int(rng.integers(0, len(choices)))
            params[name] = choices[idx]
        else:
            raise ValueError(
                f"Unknown search space type {kind!r} for {name!r} "
                "(expected loguniform|float|uniform|int|choice)"
            )
    return params


def aggregate_multi_seed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean±std of roc_auc / pr_auc across seed evaluation rows."""
    if not rows:
        raise ValueError("multi-seed rows must be non-empty")

    seeds = [int(r["seed"]) for r in rows]
    roc = np.asarray([float(r["roc_auc"]) for r in rows], dtype=float)
    pr = np.asarray([float(r["pr_auc"]) for r in rows], dtype=float)

    return {
        "n_seeds": len(rows),
        "seeds": seeds,
        "roc_auc_mean": float(np.mean(roc)),
        "roc_auc_std": float(np.std(roc, ddof=0)),
        "pr_auc_mean": float(np.mean(pr)),
        "pr_auc_std": float(np.std(pr, ddof=0)),
        "roc_auc_per_seed": roc.tolist(),
        "pr_auc_per_seed": pr.tolist(),
        "rows": rows,
    }


def _build_trial_config(
    study_cfg: dict[str, Any],
    *,
    trial_params: dict[str, Any],
    seed: int,
    run_id: str,
    outputs_dir: str | Path,
) -> dict[str, Any]:
    """Map HPO study config + sampled params into a run_experiment config."""
    fixed = dict(study_cfg.get("lightgbm_fixed") or {})
    lgbm = {**fixed, **trial_params}

    cfg: dict[str, Any] = {
        "run_id": run_id,
        "model": "lightgbm",
        "seed": int(seed),
        "data": dict(study_cfg.get("data") or {}),
        "feature_exclude": list(
            study_cfg.get("feature_exclude") or [ID_COL, TARGET_COL]
        ),
        "smoke": bool(study_cfg.get("smoke", False)),
        "smoke_rows": int(study_cfg.get("smoke_rows", 5000)),
        "lightgbm": lgbm,
        "outputs_dir": str(outputs_dir),
    }
    feature_groups = study_cfg.get("feature_groups")
    if feature_groups:
        cfg["feature_groups"] = list(feature_groups)
    return cfg


def run_hpo_study(study_cfg: dict[str, Any]) -> dict[str, Any]:
    """Random-search HPO on fixed time-based validation; multi-seed best params.

    Writes under outputs/hpo/<study_name>/ (or study_cfg['outputs_dir']/<study_name>/):
      - best_params.yaml
      - trials.csv
      - study_summary.json
      - multi_seed.json
    """
    study_name = str(study_cfg.get("study_name") or "unnamed_study")
    n_trials = int(study_cfg.get("n_trials", 10))
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")

    seed = int(study_cfg.get("seed", 42))
    search_space = study_cfg.get("search_space") or {}
    if not search_space:
        raise ValueError("search_space is required in the tuning config")

    multi_seeds = [int(s) for s in (study_cfg.get("multi_seed") or [42, 43, 44])]

    base_out = study_cfg.get("outputs_dir")
    if base_out:
        study_dir = _resolve_path(base_out) / study_name
    else:
        study_dir = PROJECT_ROOT / "outputs" / "hpo" / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    trial_runs_dir = study_dir / "trial_runs"
    trial_runs_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    trial_rows: list[dict[str, Any]] = []
    best_idx = -1
    best_roc = -np.inf

    for t in range(n_trials):
        sampled = sample_search_space(search_space, rng)
        run_id = f"{study_name}_trial_{t:03d}"
        exp_cfg = _build_trial_config(
            study_cfg,
            trial_params=sampled,
            seed=seed,
            run_id=run_id,
            outputs_dir=trial_runs_dir,
        )
        result = run_experiment(exp_cfg)
        metrics = result.get("metrics") or {}
        roc = float(metrics["roc_auc"])
        pr = float(metrics["pr_auc"])
        row = {
            "trial": t,
            "run_id": run_id,
            "seed": seed,
            "roc_auc": roc,
            "pr_auc": pr,
            **{k: sampled[k] for k in sampled},
        }
        trial_rows.append(row)
        if roc > best_roc:
            best_roc = roc
            best_idx = t

    if best_idx < 0:
        raise RuntimeError("HPO produced no successful trials")

    best_row = trial_rows[best_idx]
    best_params = {k: best_row[k] for k in search_space.keys() if k in best_row}

    # Multi-seed retrain of best params (still on fixed outer val)
    multi_rows: list[dict[str, Any]] = []
    for ms in multi_seeds:
        run_id = f"{study_name}_multiseed_{ms}"
        exp_cfg = _build_trial_config(
            study_cfg,
            trial_params=best_params,
            seed=ms,
            run_id=run_id,
            outputs_dir=trial_runs_dir,
        )
        result = run_experiment(exp_cfg)
        metrics = result.get("metrics") or {}
        multi_rows.append(
            {
                "seed": ms,
                "run_id": run_id,
                "roc_auc": float(metrics["roc_auc"]),
                "pr_auc": float(metrics["pr_auc"]),
            }
        )
    multi_summary = aggregate_multi_seed(multi_rows)

    # Artifacts
    with open(study_dir / "best_params.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(best_params, f, sort_keys=False)

    trials_df = pd.DataFrame(trial_rows)
    trials_csv = study_dir / "trials.csv"
    trials_df.to_csv(trials_csv, index=False)

    study_summary = {
        "study_name": study_name,
        "n_trials": n_trials,
        "seed": seed,
        "objective": "maximize_val_roc_auc",
        "split": "time_ordered_validation",
        "smoke": bool(study_cfg.get("smoke", False)),
        "best_trial": int(best_idx),
        "best_roc_auc": float(best_row["roc_auc"]),
        "best_pr_auc": float(best_row["pr_auc"]),
        "best_params": best_params,
        "multi_seed_roc_auc_mean": multi_summary["roc_auc_mean"],
        "multi_seed_roc_auc_std": multi_summary["roc_auc_std"],
        "multi_seed_pr_auc_mean": multi_summary["pr_auc_mean"],
        "multi_seed_pr_auc_std": multi_summary["pr_auc_std"],
        "feature_groups": list(study_cfg.get("feature_groups") or []),
        "lightgbm_fixed": dict(study_cfg.get("lightgbm_fixed") or {}),
    }
    with open(study_dir / "study_summary.json", "w", encoding="utf-8") as f:
        json.dump(study_summary, f, indent=2)

    with open(study_dir / "multi_seed.json", "w", encoding="utf-8") as f:
        json.dump(multi_summary, f, indent=2)

    return {
        "study_name": study_name,
        "study_dir": study_dir.as_posix(),
        "best_params": best_params,
        "best_roc_auc": float(best_row["roc_auc"]),
        "best_pr_auc": float(best_row["pr_auc"]),
        "n_trials": n_trials,
        "study_summary": study_summary,
        "multi_seed": multi_summary,
        "trials": trial_rows,
    }


def load_tuning_config(path: str | Path) -> dict[str, Any]:
    cfg_path = _resolve_path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Tuning config not found: {cfg_path.as_posix()}")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Tuning config must be a mapping: {cfg_path.as_posix()}")
    return cfg
