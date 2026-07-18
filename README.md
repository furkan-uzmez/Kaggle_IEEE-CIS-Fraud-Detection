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

## Structure

```text
.
├── configs/experiments/   # YAML experiment configs
├── data/
│   ├── raw/               # competition CSVs (gitignored; copy or symlink)
│   ├── interim/           # cleaned joins
│   └── splits/            # time-aware train/valid/test ID manifests
├── notebooks/             # decision / analysis notebooks
├── outputs/               # metrics, models, plots (gitignored)
├── scripts/               # CLI entrypoints (prepare, train, …)
├── src/ieee_fraud/        # package
└── tests/
```

## Notes

- Never use `TransactionID` as a feature (`feature_exclude` + hard guard in `train_run`).
- Time-aware splits via `TransactionDT`; do not rely on shuffle-only KFold as the sole protocol.
- Stateful preprocessing only inside train folds / sklearn `Pipeline`.
- Phase 1 GBDT models use **native NaN** (no premature imputation for LightGBM/XGBoost).
- Paths resolve from `ieee_fraud.config.PROJECT_ROOT` (repo-relative); avoid absolute machine paths in notebooks or committed outputs.
- YAGNI: no MLflow, full CI, ensemble, or heavy HPO before the Phase 1 gate.
