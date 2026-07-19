# IEEE-CIS Fraud Detection

Leakage-safe, local tabular pipeline for the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) competition (portfolio / research use).

## Problem

- **Target:** `isFraud` (binary)
- **Primary metric:** ROC-AUC (selection and reporting)
- **Always log:** PR-AUC (class imbalance context)
- **Do not use:** Accuracy for model selection
- Competition test has **no labels** — claims use CV / OOF / holdout only

### Phase 1 contract (frozen)

| Item | Decision |
|------|----------|
| Unit of observation | One transaction (`TransactionID`) |
| Target | `isFraud` ∈ {0, 1} |
| Primary metric | **ROC-AUC** |
| Secondary metric | **PR-AUC** (always log; rare-event guardrail) |
| Forbidden for selection | Accuracy |
| Split | Time-ordered holdout on `TransactionDT` (train earlier → validation later) |
| Feature exclusion | Never use `TransactionID` as a model feature |
| GBDT missing values | Native NaN (no premature imputation for LightGBM/XGBoost in Phase 1) |
| Preprocess | Stateful steps only inside train folds / sklearn `Pipeline` |

Same contract is recorded in `notebooks/01_data_understanding.ipynb`.

## Data placement

Place competition files under `data/raw/` (not committed). Either copy the CSVs or **symlink** them from a local extraction directory:

```text
data/raw/
  train_transaction.csv
  train_identity.csv
  test_transaction.csv
  test_identity.csv
  sample_submission.csv
```

Example symlink layout (optional):

```bash
# after extracting the Kaggle zip somewhere under the repo, e.g. data/ieee-fraud-detection/
ln -sfn ../ieee-fraud-detection/train_transaction.csv data/raw/train_transaction.csv
ln -sfn ../ieee-fraud-detection/train_identity.csv    data/raw/train_identity.csv
ln -sfn ../ieee-fraud-detection/test_transaction.csv  data/raw/test_transaction.csv
ln -sfn ../ieee-fraud-detection/test_identity.csv     data/raw/test_identity.csv
ln -sfn ../ieee-fraud-detection/sample_submission.csv data/raw/sample_submission.csv
```

## Install

Requires [uv](https://github.com/astral-sh/uv) and Python ≥ 3.11.

```bash
uv sync --extra dev
```

Optional GPU XGBoost extra:

```bash
uv sync --extra dev --extra gpu-xgb
```

## Reproduce Phase 1

After data is in `data/raw/`:

```bash
# 1) Join + structural clean + time-ordered split manifests
uv run python scripts/prepare_data.py

# 2) Baseline portfolio (metrics → outputs/runs/<run_id>/metrics.json)
uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
uv run python scripts/train.py --config configs/experiments/002_logreg_base.yaml
uv run python scripts/train.py --config configs/experiments/003_lgbm_base.yaml
```

Validation is the **time-ordered holdout** from `data/splits/` (`n_train=413378`, `n_val=88581`). Competition test has no labels.

### Smoke pre-flight

Before a long full train (especially GBDT), set `smoke: true` in the experiment YAML (uses `smoke_rows`, default `5000`) and run once:

```bash
# edit configs/experiments/003_lgbm_base.yaml → smoke: true
uv run python scripts/train.py --config configs/experiments/003_lgbm_base.yaml
# on success, set smoke: false and re-run for the portfolio metric
```

Smoke subsamples after time-sort so the pipeline, artifact paths, and metric write path are exercised without a full-data train.

### Phase 1 baseline metrics

Holdout metrics from `outputs/runs/*/metrics.json` (full data, `smoke: false`):

| run_id | model | ROC-AUC | PR-AUC |
|--------|-------|---------|--------|
| 001_prior_baseline | prior | 0.500000 | 0.034341 |
| 002_logreg_base | logreg | 0.844758 | 0.425078 |
| 003_lgbm_base | lightgbm | 0.917827 | 0.577974 |

Primary selection metric is **ROC-AUC**; **PR-AUC** is always logged. Do not rank models by Accuracy.

## Reproduce Phase 2

Phase 2 adds feature groups (`base` / `identity` / stub `history`), random-search HPO, multi-seed finalist lock, full-data final train, and competition-test predict.

```bash
# 0) Same prepare as Phase 1 (if not already done)
uv run python scripts/prepare_data.py

# 1) Feature-group experiment (base + identity vs Phase 1 all-columns LGBM)
uv run python scripts/train.py --config configs/experiments/004_lgbm_identity.yaml

# 2) HPO on fixed time-ordered validation (prefer full data before LB)
#    Quick smoke study (params currently locked into configs/final.yaml):
uv run python scripts/tune.py --config configs/tuning/lightgbm.yaml --smoke --n-trials 5 --study-name lgbm_phase2_hpo_smoke
#    Full-data re-tune (recommended before a serious leaderboard push):
uv run python scripts/tune.py --config configs/tuning/lightgbm.yaml

# 3) Finalist train (writes model.joblib under outputs/runs/final_lgbm/)
uv run python scripts/train.py --config configs/final.yaml

# 4) Competition test → outputs/submission.csv (no labels / no metrics on test)
uv run python scripts/predict.py --config configs/final.yaml
```

### Feature groups

| Group | Role |
|-------|------|
| `base` | Transaction-side columns (excludes ID, target, identity) |
| `identity` | `id_*`, Device*, `has_identity` when present |
| `history` | Stub (empty) — reserved for future time-safe aggregations |

Configured via `feature_groups` in experiment / tuning / final YAML. When omitted, training keeps Phase 1 “all non-excluded columns” behavior.

### Phase 2 finalist metrics

Holdout metrics from `outputs/runs/final_lgbm/metrics.json` (full data, `smoke: false`, seed 42, `feature_groups: [base, identity]`):

| run_id | model | ROC-AUC | PR-AUC | n_features |
|--------|-------|---------|--------|------------|
| final_lgbm | lightgbm | 0.923366 | 0.603556 | 433 |

Primary selection metric is **ROC-AUC**; **PR-AUC** is always logged. Do not rank models by Accuracy.

**Honesty note:** hyperparameters in `configs/final.yaml` come from a **smoke HPO** study (`n_trials=5`, early-time ~5k/1k subsample under `outputs/hpo/lgbm_phase2_hpo_smoke/`). Full-data finalist metrics above are real, but params were **not** selected on the full training set. **Re-tune on full data** (`scripts/tune.py` without `--smoke`) and re-lock `configs/final.yaml` before a serious leaderboard push.

**Ensemble:** not implemented (optional Task 13). Single-model LightGBM finalist only.

Analysis notebooks: `notebooks/03_model_analysis.ipynb`, `notebooks/04_final_results.ipynb` (report-only; no training loops).

## Structure

```text
.
├── configs/
│   ├── experiments/       # YAML experiment configs (baselines + identity)
│   ├── final.yaml         # locked finalist
│   └── tuning/            # HPO search spaces
├── data/
│   ├── raw/               # competition CSVs (gitignored; copy or symlink)
│   ├── interim/           # cleaned joins
│   └── splits/            # time-aware train/valid/test ID manifests
├── notebooks/             # decision / analysis notebooks
├── outputs/               # metrics, models, HPO, plots (gitignored)
├── scripts/               # CLI: prepare, train, tune, predict
├── src/ieee_fraud/        # package
└── tests/
```

## Notes

- Never use `TransactionID` as a feature (`feature_exclude` + hard guard in `train_run` / `predict_run`).
- Time-aware splits via `TransactionDT`; do not rely on shuffle-only KFold as the sole protocol.
- Stateful preprocessing only inside train folds / sklearn `Pipeline`.
- GBDT models use **native NaN** (no premature imputation for LightGBM/XGBoost).
- Paths resolve from `ieee_fraud.config.PROJECT_ROOT` (repo-relative); avoid absolute machine paths in notebooks or committed outputs.
- Competition test is unlabeled: never use it for model selection or metrics.
- YAGNI: no MLflow, full CI, or ensemble in Phase 1–2; HPO is lightweight NumPy random search (no Optuna).
