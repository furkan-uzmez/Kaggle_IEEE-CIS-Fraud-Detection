# IEEE-CIS Fraud Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a leakage-safe, local, portfolio-grade IEEE-CIS fraud pipeline with decision notebooks, a Phase 1 baseline portfolio (naive + logistic + GPU GBDT), and a clear Phase 2 path to HPO/FE/submission.

**Architecture:** Notebooks decide (better-jupyter four-layer flow); `src/ieee_fraud` holds reusable load/clean/split/features/eval; `scripts/` execute prepare/train/tune/predict; configs YAML define experiments; outputs hold metrics and OOF artifacts.

**Tech Stack:** Python 3.11+, uv, pandas, numpy, scikit-learn, lightgbm (GPU if available), pyyaml, pytest, jupyter; optional xgboost/catboost in Phase 2.

**Spec:** `docs/superpowers/specs/2026-07-19-ieee-cis-fraud-detection-design.md` (Approved + skill-revised Rev 1)

## Global Constraints

- Primary selection metric: **ROC-AUC**; always log **PR-AUC**; never use Accuracy for model selection.
- Target: `isFraud`; unit: one `TransactionID`; never use `TransactionID` as a model feature.
- Time-aware validation via `TransactionDT`; no shuffle-only KFold as sole protocol.
- Stateful preprocess only inside train folds / `Pipeline`; Phase 1 GBDT uses **native NaN**.
- Paths: repo-relative via `PROJECT_ROOT`; no `/home/...` in notebooks or committed outputs.
- Notebook craft: `better-jupyter-notebook` only (no skill lists / agent meta in `.ipynb`).
- Phase 1 gate before HPO/ensemble/LB chase; ensemble only after tuned single-model floor.
- Package name: `ieee_fraud` under `src/ieee_fraud/`.
- Competition test has no labels — claims use CV/OOF/holdout only.

---

## File map (create)

```text
.gitignore
.python-version
pyproject.toml
README.md
configs/experiments/001_prior_baseline.yaml
configs/experiments/002_logreg_base.yaml
configs/experiments/003_lgbm_base.yaml
src/ieee_fraud/__init__.py
src/ieee_fraud/config.py
src/ieee_fraud/data/__init__.py
src/ieee_fraud/data/load.py
src/ieee_fraud/data/validate.py
src/ieee_fraud/data/clean.py
src/ieee_fraud/data/split.py
src/ieee_fraud/eval/__init__.py
src/ieee_fraud/eval/metrics.py
src/ieee_fraud/models/__init__.py
src/ieee_fraud/models/baselines.py
src/ieee_fraud/models/train_run.py
scripts/prepare_data.py
scripts/train.py
scripts/predict.py          # Phase 2 / late Phase 1 stub OK
notebooks/01_data_understanding.ipynb
notebooks/02_baseline_and_feature_analysis.ipynb
tests/test_clean.py
tests/test_split.py
tests/test_metrics.py
tests/test_load_join.py
data/raw/.gitkeep
data/interim/.gitkeep
data/splits/.gitkeep
outputs/.gitkeep
```

Phase 2 (later tasks): `src/ieee_fraud/features/*`, `scripts/tune.py`, `notebooks/03_*.ipynb`, `notebooks/04_*.ipynb`, more configs.

---

### Task 1: Project scaffold (uv + layout + gitignore + README)

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `README.md`
- Create: `src/ieee_fraud/__init__.py`, `src/ieee_fraud/config.py`
- Create: `data/raw/.gitkeep`, `data/interim/.gitkeep`, `data/splits/.gitkeep`, `outputs/.gitkeep`
- Create: `notebooks/.gitkeep`, `configs/experiments/.gitkeep`, `tests/.gitkeep`

**Interfaces:**
- Produces: `ieee_fraud.config.PROJECT_ROOT`, `DATA_RAW`, `DATA_INTERIM`, `DATA_SPLITS`, `OUTPUTS`, `DEFAULT_SEED`

- [ ] **Step 1: Write `src/ieee_fraud/config.py`**

```python
from __future__ import annotations

from pathlib import Path

DEFAULT_SEED = 42
TARGET_COL = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"

# Resolve repo root: prefer env override, else walk up from this file
_PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "pyproject.toml").exists():
    # fallback when installed editable in unusual layouts
    PROJECT_ROOT = Path.cwd()

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"
OUTPUTS = PROJECT_ROOT / "outputs"
CONFIGS = PROJECT_ROOT / "configs"
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "ieee-fraud"
version = "0.1.0"
description = "IEEE-CIS Fraud Detection — leakage-safe tabular pipeline"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "pandas>=2.1",
  "numpy>=1.26",
  "scikit-learn>=1.4",
  "lightgbm>=4.3",
  "pyyaml>=6.0",
  "pyarrow>=14.0",
  "jupyter>=1.0",
  "matplotlib>=3.8",
  "seaborn>=0.13",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.4"]
gpu-xgb = ["xgboost>=2.0"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/ieee_fraud"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 3: Write `.python-version`**

```text
3.11
```

- [ ] **Step 4: Write `.gitignore`**

```gitignore
# data & artifacts
data/raw/*
!data/raw/.gitkeep
data/interim/*
!data/interim/.gitkeep
data/splits/*
!data/splits/.gitkeep
outputs/*
!outputs/.gitkeep
*.csv
*.parquet
!**/sample*.csv

# python
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.mypy_cache/
*.egg-info/
dist/
build/

# notebooks noise
.ipynb_checkpoints/
**/.ipynb_checkpoints/

# env / secrets
.env
.kaggle/
**/kaggle.json

# OS / IDE
.DS_Store
.idea/
.vscode/
```

- [ ] **Step 5: Write README stub (Phase 1 contract)**

Include sections: Problem (isFraud, ROC-AUC + PR-AUC), Data placement (`data/raw/` file names), Install (`uv sync`), Reproduce Phase 1 commands (`prepare_data.py`, `train.py --config ...`), Structure diagram, Notes (no TransactionID as feature, time-aware split).

- [ ] **Step 6: Create empty package and dirs**

```bash
cd "/home/furkan/Projects/Kaggle_IEEE-CIS Fraud Detection"
mkdir -p src/ieee_fraud data/raw data/interim data/splits outputs notebooks configs/experiments tests scripts
printf '' > src/ieee_fraud/__init__.py
touch data/raw/.gitkeep data/interim/.gitkeep data/splits/.gitkeep outputs/.gitkeep
```

- [ ] **Step 7: Install env**

```bash
uv sync --extra dev
uv run python -c "from ieee_fraud.config import PROJECT_ROOT, TARGET_COL; print(PROJECT_ROOT, TARGET_COL)"
```

Expected: prints project root path and `isFraud`.

- [ ] **Step 8: Commit (if git available)**

```bash
git init  # only if not already a repo
git add pyproject.toml .python-version .gitignore README.md src/ieee_fraud data/**/.gitkeep
git commit -m "chore: scaffold ieee-fraud uv project and layout"
```

---

### Task 2: Load + join + structural clean (TDD)

**Files:**
- Create: `src/ieee_fraud/data/load.py`, `validate.py`, `clean.py`
- Create: `tests/test_load_join.py`, `tests/test_clean.py`

**Interfaces:**
- Produces:
  - `load_transaction(path: Path) -> pd.DataFrame`
  - `load_identity(path: Path) -> pd.DataFrame`
  - `join_transaction_identity(transaction, identity) -> pd.DataFrame`
  - `add_identity_coverage_flag(df) -> pd.DataFrame` adds `has_identity` bool
  - `structural_clean(df: pd.DataFrame) -> pd.DataFrame` deterministic only
  - `validate_required_columns(df, required: list[str]) -> None` raises `ValueError`

- [ ] **Step 1: Write failing tests for join + coverage**

```python
# tests/test_load_join.py
import pandas as pd
from ieee_fraud.data.load import join_transaction_identity, add_identity_coverage_flag


def test_left_join_keeps_all_transactions():
    tr = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [10, 20, 30], "isFraud": [0, 1, 0]})
    ident = pd.DataFrame({"TransactionID": [1], "DeviceType": ["mobile"]})
    out = join_transaction_identity(tr, ident)
    assert len(out) == 3
    assert out.loc[out["TransactionID"] == 1, "DeviceType"].iloc[0] == "mobile"
    assert pd.isna(out.loc[out["TransactionID"] == 2, "DeviceType"].iloc[0])


def test_identity_coverage_flag():
    df = pd.DataFrame({"TransactionID": [1, 2], "DeviceType": ["mobile", None]})
    out = add_identity_coverage_flag(df, identity_cols=["DeviceType"])
    assert out["has_identity"].tolist() == [True, False]
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
uv run pytest tests/test_load_join.py -v
```

Expected: FAIL (import or missing functions).

- [ ] **Step 3: Implement load/join**

```python
# src/ieee_fraud/data/load.py
from __future__ import annotations

from pathlib import Path
import pandas as pd

from ieee_fraud.config import ID_COL


def load_transaction(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_identity(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def join_transaction_identity(
    transaction: pd.DataFrame,
    identity: pd.DataFrame,
    on: str = ID_COL,
) -> pd.DataFrame:
    return transaction.merge(identity, on=on, how="left")


def add_identity_coverage_flag(
    df: pd.DataFrame,
    identity_cols: list[str],
    flag_col: str = "has_identity",
) -> pd.DataFrame:
    out = df.copy()
    present = [c for c in identity_cols if c in out.columns]
    if not present:
        out[flag_col] = False
        return out
    out[flag_col] = out[present].notna().any(axis=1)
    return out
```

- [ ] **Step 4: Write failing clean tests**

```python
# tests/test_clean.py
import pandas as pd
from ieee_fraud.data.clean import structural_clean, drop_constant_columns


def test_structural_clean_does_not_impute_medians():
    df = pd.DataFrame({"a": [1.0, None, 3.0], "TransactionID": [1, 2, 3]})
    out = structural_clean(df)
    assert out["a"].isna().sum() == 1  # still missing


def test_drop_constant_columns():
    df = pd.DataFrame({"const": [1, 1, 1], "vary": [1, 2, 3]})
    out = drop_constant_columns(df, exclude=["const"])  # exclude keeps protected cols if desired
    # default: drop columns with nunique <= 1 among non-excluded
    out2 = drop_constant_columns(df, exclude=[])
    assert "const" not in out2.columns
    assert "vary" in out2.columns
```

- [ ] **Step 5: Implement clean + validate**

```python
# src/ieee_fraud/data/clean.py
from __future__ import annotations

import pandas as pd


def structural_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, pre-split safe cleaning only. No learned imputation."""
    out = df.copy()
    # strip object categoricals known-safe
    for col in out.select_dtypes(include=["object"]).columns:
        out[col] = out[col].astype("string").str.strip()
    return out


def drop_constant_columns(df: pd.DataFrame, exclude: list[str] | None = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    keep = []
    for c in df.columns:
        if c in exclude:
            keep.append(c)
            continue
        if df[c].nunique(dropna=False) > 1:
            keep.append(c)
    return df[keep]


# src/ieee_fraud/data/validate.py
from __future__ import annotations

import pandas as pd


def validate_required_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
```

- [ ] **Step 6: Run tests — expect PASS**

```bash
uv run pytest tests/test_load_join.py tests/test_clean.py -v
```

- [ ] **Step 7: Commit**

```bash
git add src/ieee_fraud/data tests/test_load_join.py tests/test_clean.py
git commit -m "feat: add transaction-identity join and structural clean"
```

---

### Task 3: Time-aware split manifests (TDD)

**Files:**
- Create: `src/ieee_fraud/data/split.py`
- Create: `tests/test_split.py`
- Create: `scripts/prepare_data.py`

**Interfaces:**
- Produces:
  - `time_ordered_split(df, time_col, train_frac, val_frac, test_frac) -> dict[str, pd.Index]`
  - `assert_no_id_overlap(parts: dict[str, pd.Series]) -> None`
  - `save_split_ids(parts, out_dir: Path) -> None` writes parquet/csv of IDs
  - CLI `scripts/prepare_data.py` writes interim parquet + splits

- [ ] **Step 1: Failing split tests**

```python
# tests/test_split.py
import pandas as pd
import pytest
from ieee_fraud.data.split import time_ordered_split, assert_no_id_overlap


def test_time_ordered_split_is_chronological():
    df = pd.DataFrame({
        "TransactionID": range(10),
        "TransactionDT": list(range(10)),
        "isFraud": [0, 1] * 5,
    })
    parts = time_ordered_split(df, time_col="TransactionDT", id_col="TransactionID",
                              train_frac=0.6, val_frac=0.2, test_frac=0.2)
    train_ids, val_ids, test_ids = parts["train"], parts["validation"], parts["test"]
    train_max = df.set_index("TransactionID").loc[train_ids, "TransactionDT"].max()
    val_min = df.set_index("TransactionID").loc[val_ids, "TransactionDT"].min()
    assert train_max <= val_min


def test_overlap_assert_raises():
    with pytest.raises(AssertionError):
        assert_no_id_overlap({
            "train": pd.Series([1, 2]),
            "validation": pd.Series([2, 3]),
        })
```

- [ ] **Step 2: Run — FAIL**

```bash
uv run pytest tests/test_split.py -v
```

- [ ] **Step 3: Implement split**

```python
# src/ieee_fraud/data/split.py
from __future__ import annotations

from pathlib import Path
import pandas as pd

from ieee_fraud.config import ID_COL, TIME_COL


def time_ordered_split(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    id_col: str = ID_COL,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[str, pd.Series]:
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    ordered = df.sort_values(time_col).reset_index(drop=True)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = ordered.iloc[:n_train][id_col].reset_index(drop=True)
    val = ordered.iloc[n_train : n_train + n_val][id_col].reset_index(drop=True)
    test = ordered.iloc[n_train + n_val :][id_col].reset_index(drop=True)
    parts = {"train": train, "validation": val, "test": test}
    assert_no_id_overlap(parts)
    return parts


def assert_no_id_overlap(parts: dict[str, pd.Series]) -> None:
    seen: set = set()
    for name, ids in parts.items():
        s = set(ids.tolist())
        if seen & s:
            raise AssertionError(f"ID overlap involving split {name}: {seen & s}")
        seen |= s


def save_split_ids(parts: dict[str, pd.Series], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ids in parts.items():
        path = out_dir / f"{name}_ids.csv"
        pd.DataFrame({ID_COL: ids}).to_csv(path, index=False)
```

- [ ] **Step 4: Implement `scripts/prepare_data.py`**

Behavior:

1. Read `data/raw/train_transaction.csv` + `train_identity.csv` (fail with clear message if missing).
2. Join, add `has_identity`, structural_clean.
3. Optionally downcast float64→float32 / int64→int32 for memory (no median impute).
4. Write `data/interim/train_joined.parquet` (or csv if parquet fails).
5. `time_ordered_split` → `data/splits/{train,validation,test}_ids.csv`.
6. Print repo-relative paths and row counts only.

```python
# scripts/prepare_data.py — argparse, main guard
# use ieee_fraud.config paths; never print absolute home paths in logs if avoidable
# print path.relative_to(PROJECT_ROOT).as_posix()
```

- [ ] **Step 5: Tests pass**

```bash
uv run pytest tests/test_split.py -v
```

- [ ] **Step 6: Dry-run prepare without data (expect clear error)**

```bash
uv run python scripts/prepare_data.py
```

Expected: non-zero exit, message that raw CSVs are missing under `data/raw/`.

- [ ] **Step 7: Commit**

```bash
git add src/ieee_fraud/data/split.py scripts/prepare_data.py tests/test_split.py
git commit -m "feat: time-ordered split manifests and prepare_data script"
```

---

### Task 4: Metrics helpers (ROC-AUC + PR-AUC)

**Files:**
- Create: `src/ieee_fraud/eval/metrics.py`
- Create: `tests/test_metrics.py`

**Interfaces:**
- Produces: `binary_ranking_metrics(y_true, y_score) -> dict[str, float]` keys `roc_auc`, `pr_auc`

- [ ] **Step 1: Failing test**

```python
# tests/test_metrics.py
import numpy as np
from ieee_fraud.eval.metrics import binary_ranking_metrics


def test_perfect_ranking_scores_one():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_ranking_metrics(y, s)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_returns_both_keys():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.4, 0.6, 0.3, 0.7])
    m = binary_ranking_metrics(y, s)
    assert set(m) >= {"roc_auc", "pr_auc"}
```

- [ ] **Step 2: Implement**

```python
# src/ieee_fraud/eval/metrics.py
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_ranking_metrics(y_true, y_score) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }
```

- [ ] **Step 3: pytest PASS + commit**

```bash
uv run pytest tests/test_metrics.py -v
git add src/ieee_fraud/eval tests/test_metrics.py
git commit -m "feat: add ROC-AUC and PR-AUC metric helpers"
```

---

### Task 5: Baseline portfolio training script

**Files:**
- Create: `src/ieee_fraud/models/baselines.py`, `src/ieee_fraud/models/train_run.py`
- Create: `scripts/train.py`
- Create: `configs/experiments/001_prior_baseline.yaml`, `002_logreg_base.yaml`, `003_lgbm_base.yaml`

**Interfaces:**
- Produces: `run_experiment(config: dict) -> dict` writes under `outputs/runs/<run_id>/`:
  - `config.yaml`, `metrics.json` (`roc_auc`, `pr_auc`, fold/split details), `oof_or_val_predictions.csv`, `run_metadata.json`
- Models:
  - `prior_predict(y_train) -> float` constant score = positive rate
  - `fit_logreg(X_train, y_train, cat_cols, num_cols)` Pipeline with fold-local impute/OHE/scale
  - `fit_lgbm(X_train, y_train, cat_cols, ...)` native NaN, optional `scale_pos_weight`

**Config shape (all three YAMLs):**

```yaml
run_id: 001_prior_baseline
model: prior   # prior | logreg | lightgbm
seed: 42
data:
  interim_path: data/interim/train_joined.parquet
  splits_dir: data/splits
feature_exclude:
  - TransactionID
  - isFraud
smoke: false
smoke_rows: 5000
lightgbm:
  n_estimators: 200
  learning_rate: 0.05
  num_leaves: 63
  # device: gpu  # enable when CUDA build available
```

- [ ] **Step 1: Implement baselines module** (prior constant; sklearn Pipeline for logreg; LGBMClassifier with categorical support / pandas category)

- [ ] **Step 2: Implement `train_run.py`**

Logic:

1. Load interim + split ID lists.
2. Build train/val frames by ID membership (validation for metrics; do not touch competition test).
3. Drop `feature_exclude` + target from X.
4. Fit model on train only; predict_proba on val.
5. `binary_ranking_metrics`; write artifacts.
6. If `smoke: true`, subsample `smoke_rows` after sort-by-time for speed.

- [ ] **Step 3: CLI `scripts/train.py --config configs/experiments/001_prior_baseline.yaml`**

```bash
uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
```

- [ ] **Step 4: Smoke configs**

Add or set `smoke: true` temporarily for `003_lgbm_base.yaml` first run; after success, full run with `smoke: false`.

- [ ] **Step 5: Without data — clear error**

```bash
uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
```

Expected: error mentioning missing interim/splits (run prepare_data first).

- [ ] **Step 6: Unit-level test for prior baseline metrics shape** (synthetic frame in pytest, no full CSV)

```python
def test_prior_constant_score_between_0_and_1():
    y = np.array([0, 0, 0, 1])
    from ieee_fraud.models.baselines import prior_positive_rate
    assert prior_positive_rate(y) == 0.25
```

- [ ] **Step 7: Commit**

```bash
git add src/ieee_fraud/models scripts/train.py configs/experiments
git commit -m "feat: baseline portfolio train script (prior, logreg, lightgbm)"
```

---

### Task 6: Acquire data + run prepare + Phase 1 trains

**Files:** none new (ops task); document in README if needed.

**Interfaces:**
- Consumes: Kaggle competition files in `data/raw/`

- [ ] **Step 1: Download competition data** (user credentials required)

```bash
# either:
kaggle competitions download -c ieee-fraud-detection -p data/raw
# unzip into data/raw so these exist:
# train_transaction.csv train_identity.csv test_transaction.csv test_identity.csv sample_submission.csv
```

Follow `kaggle-asset-integration` patterns; never commit `kaggle.json`.

- [ ] **Step 2: prepare_data**

```bash
uv run python scripts/prepare_data.py
```

Expected: interim file + three split ID files; printed train/val/test sizes and fraud rates.

- [ ] **Step 3: Smoke train all three baselines**

```bash
uv run python scripts/train.py --config configs/experiments/001_prior_baseline.yaml
uv run python scripts/train.py --config configs/experiments/002_logreg_base.yaml
uv run python scripts/train.py --config configs/experiments/003_lgbm_base.yaml
```

Expected: `outputs/runs/<run_id>/metrics.json` with both `roc_auc` and `pr_auc`.

- [ ] **Step 4: Sanity check metrics**

```bash
uv run python - <<'PY'
import json
from pathlib import Path
for p in Path("outputs/runs").glob("*/metrics.json"):
    print(p.parent.name, json.loads(p.read_text()))
PY
```

Expected: GBDT ROC-AUC > prior ROC-AUC (typically); if not, investigate leakage/bugs before proceeding.

- [ ] **Step 5: Commit only non-data artifacts** (configs, code). Do **not** commit raw CSVs or large interim.

---

### Task 7: Notebook 01 — data understanding

**Files:**
- Create: `notebooks/01_data_understanding.ipynb`

**Interfaces:**
- Consumes: `data/raw/*` or interim if preferred for speed
- Produces: decision log in Markdown (O/I/A); does **not** write models

- [ ] **Step 1: Create notebook with sections (better-jupyter)**

Opening Markdown (reader-facing only):

```markdown
# 01 — Data Understanding

Layer-1 EDA for IEEE-CIS Fraud Detection. Defines the prediction problem,
audits transaction + identity tables, and freezes structural cleaning and
time-aware split decisions for later training scripts.

**Does not:** train GBDT, run HPO, or build a Kaggle submission.
```

Required sections:

0. Problem Contract table (binary class, `isFraud`, ROC-AUC primary, PR-AUC secondary, risks)
1. Setup (`PROJECT_ROOT`, seeds, paths relative print)
2. Load + join + validation
3. Missingness + identity coverage plots
4. Target imbalance
5. Feature audit + cardinality + `TransactionDT` / fraud-over-time
6. Leakage inventory (`TransactionID` excluded; entity notes)
7. Split design confirmation (align with `data/splits` if already created)
8. Decision log O/I/A → cleaning policy, split, baseline preprocess requirements, FE hypotheses

Graphics: follow design §5.1 (balance, missingness, DT, cardinality, etc.).

- [ ] **Step 2: Run All from top to bottom**

- [ ] **Step 3: Fill all numeric Markdown from actual outputs** (no fabricated shapes)

- [ ] **Step 4: Commit notebook with outputs stripped or kept small**

Prefer nbstripout / clear heavy outputs if file is huge; keep decision Markdown.

```bash
git add notebooks/01_data_understanding.ipynb
git commit -m "docs: add data understanding notebook with decision log"
```

---

### Task 8: Notebook 02 + experiment matrix verification

**Files:**
- Create: `notebooks/02_baseline_and_feature_analysis.ipynb`
- Modify: experiment YAMLs if 01 decisions require feature lists

**Interfaces:**
- Consumes: `data/splits`, `outputs/runs/*/metrics.json`

- [ ] **Step 1: Notebook sections**

1. Opening: baseline + experiment design only; no HPO loops
2. Verify split manifests (counts, time ranges, no overlap)
3. Load run metrics table (prior/logreg/lgbm)
4. ROC/PR curves from saved val predictions if present
5. Feature group hypotheses for Phase 2 (`base_transaction`, `identity`, later `history`)
6. Experiment matrix table pointing at `configs/experiments/*.yaml`
7. HPO design notes (search space sketch only)
8. O/I/A: Phase 1 gate recommendation

- [ ] **Step 2: Run All; fill numbers from `metrics.json`**

- [ ] **Step 3: Commit**

```bash
git add notebooks/02_baseline_and_feature_analysis.ipynb configs/experiments
git commit -m "docs: baseline analysis notebook and experiment matrix"
```

---

### Task 9: Phase 1 gate (portfolio complete)

**Files:**
- Modify: `README.md` with real commands and metric table placeholders filled from runs

- [ ] **Step 1: Gate checklist**

- [ ] Contract frozen in README + Notebook 01
- [ ] Splits persisted; time-ordered; no ID overlap
- [ ] Baseline portfolio metrics on disk (ROC-AUC + PR-AUC)
- [ ] Smoke pre-flight path documented
- [ ] `TransactionID` not in feature matrices
- [ ] Notebooks free of skill/agent meta
- [ ] `uv run pytest` green

```bash
uv run pytest -v
```

- [ ] **Step 2: Update README with actual Phase 1 metric summary** (from outputs)

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: Phase 1 gate — reproducible baseline portfolio"
```

**Stop for human review:** Phase 1 complete. Do not start heavy FE/HPO until user confirms Phase 2.

---

### Task 10: Phase 2 — feature registry + train integration

**Files:**
- Create: `src/ieee_fraud/features/__init__.py`, `registry.py`, `base.py`
- Modify: `train_run.py` to accept `feature_groups: list[str]`
- Create: `configs/experiments/004_lgbm_identity.yaml` (example)

**Interfaces:**
- Produces: `build_features(df, feature_groups: list[str]) -> pd.DataFrame` prediction-time safe only
- Phase 2 groups: `base` (transaction model features), `identity` (device/id cols + `has_identity`)

- [ ] **Step 1: Tests for feature builder excludes ID and target**

```python
def test_build_features_drops_id_and_target():
    df = pd.DataFrame({"TransactionID": [1], "isFraud": [0], "TransactionAmt": [10.0], "has_identity": [True]})
    from ieee_fraud.features.registry import build_features
    X = build_features(df, feature_groups=["base"])
    assert "TransactionID" not in X.columns
    assert "isFraud" not in X.columns
```

- [ ] **Step 2: Implement minimal registry + train wiring**

- [ ] **Step 3: Train ablation configs; compare metrics vs 003**

- [ ] **Step 4: Commit**

```bash
git commit -m "feat: feature groups registry and identity ablation experiment"
```

---

### Task 11: Phase 2 — HPO + multi-seed finalist

**Files:**
- Create: `scripts/tune.py`, `configs/tuning/lightgbm.yaml`
- Extend: `train.py` with `--seed` override

**Interfaces:**
- `tune.py` writes `outputs/hpo/<study>/` with `best_params.yaml`, `trials.parquet` or CSV, `study_summary.json`
- Outer validation: fixed time-based val from manifests; do not use competition test

- [ ] **Step 1: YAML search space** (learning_rate, num_leaves, min_child_samples, feature_fraction; maximize val roc_auc; log pr_auc)

- [ ] **Step 2: Implement Optuna or random search loop calling shared train fold function**

- [ ] **Step 3: Multi-seed retrain of best params (e.g. seeds 42,43,44); report mean±std**

- [ ] **Step 4: Write `configs/final.yaml` only after reviewing stability**

- [ ] **Step 5: Commit**

```bash
git commit -m "feat: HPO study script and multi-seed finalist evaluation"
```

---

### Task 12: Phase 2 — notebooks 03/04 + submission

**Files:**
- Create: `notebooks/03_model_analysis.ipynb`, `notebooks/04_final_results.ipynb`
- Create: `scripts/predict.py`

**Interfaces:**
- `predict.py`: load final model artifact, score `test` competition frames, write `outputs/submission.csv` with header `TransactionID,isFraud`
- Asserts: row count match, no NaN predictions

- [ ] **Step 1: Notebook 03** — load runs/HPO; leaderboard ROC/PR; error slices; lock rationale; no new training

- [ ] **Step 2: Train final + predict**

```bash
uv run python scripts/train.py --config configs/final.yaml
uv run python scripts/predict.py --config configs/final.yaml
```

- [ ] **Step 3: Notebook 04** — frozen report only; baseline vs final; limitations; reproduce commands

- [ ] **Step 4: Commit**

```bash
git commit -m "feat: model analysis, final report notebooks, and submission predict"
```

---

### Task 13 (optional): Ensemble

Only if Phase 2 single-model is stable and user wants LB push.

**Files:**
- Create: `src/ieee_fraud/models/ensemble.py`, `configs/experiments/ensemble_blend.yaml`

Rules: OOF-safe blend or stack; compare to tuned single GBDT; require meaningful ROC-AUC lift; log PR-AUC; no in-fold stacking leakage.

---

## Plan self-review

### Spec coverage

| Spec area | Tasks |
| --- | --- |
| Scaffold uv/README | Task 1 |
| Data acquire | Task 6 |
| Join/clean/leakage-safe prepare | Tasks 2–3 |
| Time-aware splits | Task 3 |
| Metrics ROC+PR | Task 4 |
| Baseline portfolio + train | Task 5–6 |
| Notebooks 01–02 | Tasks 7–8 |
| Phase 1 gate | Task 9 |
| FE / HPO / multi-seed | Tasks 10–11 |
| 03/04 + submission | Task 12 |
| Ensemble optional | Task 13 |
| better-jupyter rules | Tasks 7–8, 12 |
| Smoke pre-flight | Tasks 5–6 |
| No TransactionID feature | Tasks 2, 5, 10 |

### Placeholder scan

No TBD steps; data download requires user Kaggle credentials (explicit in Task 6).

### Type consistency

- Paths via `ieee_fraud.config`
- Split keys: `train` / `validation` / `test`
- Metrics keys: `roc_auc` / `pr_auc`
- ID/time/target constants shared

---

## Execution handoff

Plan complete and saved to:

`docs/superpowers/plans/2026-07-19-ieee-cis-fraud-detection.md`

**Two execution options:**

1. **Subagent-Driven (recommended)** — fresh subagent per task, review between tasks  
2. **Inline Execution** — this session, `executing-plans`, batch with checkpoints  

Which approach?
