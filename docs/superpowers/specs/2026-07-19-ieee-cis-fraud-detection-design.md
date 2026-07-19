# IEEE-CIS Fraud Detection — Design Spec

| Field | Value |
| --- | --- |
| Status | **Approved** (user, 2026-07-19) · **Skill-revised** (2026-07-19) |
| Date | 2026-07-19 |
| Project | Kaggle IEEE-CIS Fraud Detection |
| Approach | Modular `src/` + thin decision notebooks (Approach B) |
| Notebook craft standard | `better-jupyter-notebook` (+ optional `jupytext-notebook-workflows`) |
| Related | `.agent/ml-project-brief.md`, `.agent/ml-project-routing-table.md`, `.agent/skills/` |

---

## 0. Revision history

| Rev | Date | Change |
| --- | --- | --- |
| 0 | 2026-07-19 | Initial approved design (brainstorming) |
| 1 | 2026-07-19 | Cross-check against local `.agent/skills/`; add skill authority, metrics/leakage/baseline/smoke/ensemble/scaffold rules from tabular + engineering skills |

### 0.1 What changed in Rev 1 (skill-driven)

| Gap in Rev 0 | Source skills | Design change |
| --- | --- | --- |
| Metrics: rare-event risk of ROC-only | `tabular-classification-metrics` | **Required** secondary PR-AUC; Accuracy never primary/selection |
| ID / entity leakage understated | `tabular-data-leakage-audit`, `tabular-data-splitting` | Exclude `TransactionID` as feature; audit card/email as entity; dual time±group notes |
| Missingness strategy vague | `missing-data-strategy-framework` | Phase 1 default: **native-NaN GBDT**; impute only for linear baselines / experiments |
| Baseline = “one GBDT” | `tabular-ml-baseline` | Explicit **baseline portfolio** + frozen contract; MPII for Phase 2 complexity |
| No pre-flight before long GPU | `ml-training-error-prevention` | Smoke / one-batch / go-no-go before long trains |
| Ensemble timing weak | `ensemble-learning-engineering` | Ensemble only after **tuned single model**; OOF stacking only; significance optional |
| HPO protocol thin | `tabular-hpo-optimization`, `ml-tabular-evaluation` | Nested or outer holdout; no test peek |
| Finalist variance | `robust-model-evaluation-multiple-seeds`, `ml-reproducibility-seed-control` | Multi-seed check before lock / claim |
| Scaffold tooling | `uv-python-workflows`, `python-pytest-ops`, `readme-best-practices` | `uv` + minimal unit tests + README standards |
| Data acquire missing | `kaggle-asset-integration` | Explicit acquire step |
| Notebook skill sprawl | router + `better-jupyter-notebook` | **Notebook authoring** only better-jupyter (+ jupytext); other skills are agent-side |
| Outlier / PCA / synthetic / adversarial | various tabular specialists | Explicit **non-core Phase 1**; optional Phase 2+ |
| Threshold/calibration noise | `threshold-tuning-*`, `probability-calibration-framework` | Stay optional; never drive competition selection (ROC-AUC) |

Skills present under `.agent/skills/` that are **out of Phase 1 scope** (do not reshape core design): full CI (`github-actions-*`), public-release sanitizer, license deep-dive, adversarial testing as required gate, superpowers plugin tree, karpathy pack as architecture.

---

## 1. Problem and success criteria

### 1.1 Prediction problem

| Field | Decision |
| --- | --- |
| Problem type | Binary classification with probability output |
| Unit of observation | One transaction (`TransactionID`) |
| Target | `isFraud` |
| **Primary metric (selection + Kaggle)** | **ROC-AUC** (competition contract) |
| **Required secondary (guardrail)** | **PR-AUC** (rare-event ranking; catches ROC optimism under huge TN) |
| Optional diagnostics | LogLoss, Brier/ECE if reporting probabilities; never Accuracy for model selection |
| Data | `train/test_transaction.csv` + `train/test_identity.csv`, left-join on `TransactionID` |
| Time key | `TransactionDT` (timedelta) → **time-aware validation**, not forecasting |
| Main risks | Extreme imbalance; incomplete identity; high-card cats; temporal drift; entity overlap (e.g. card); leakage via global encode / shuffle-only CV / ID features |

### 1.2 Project goals (phased)

1. **Phase 1 — Learning / portfolio:** clean, explainable, leakage-safe pipeline; decision-focused EDA; **baseline portfolio** (naive + simple ML + default GPU GBDT); GitHub README; reproducible scripts.
2. **Phase 2 — Performance:** feature engineering, HPO, multi-seed checks, optional ensembles, submission + CV–LB tracking — only after Phase 1 gate.

### 1.3 Phase 1 gate (done when)

- Problem contract frozen (target, metric primary+secondary, split protocol, feature exclusions).
- Notebook 01 complete with real Observation/Interpretation/Action notes (after Run All).
- Time-aware, leakage-safe split manifests persisted; ID/entity audit recorded.
- Scripted **baseline portfolio** under the same contract: naive/prior + simple ML + default GPU GBDT; CV **ROC-AUC + PR-AUC** logged.
- Pre-flight smoke for `train.py` documented (at least one tiny successful run).
- README explains data placement and how to reproduce Phase 1.

### 1.4 Non-goals (until Phase 1 gate)

- Full day-1 MLOps (Snakemake + MLflow + full CI).
- Pure time-series forecasting lifecycle skill family.
- Unsupervised primary objective; synthetic data generation as default.
- PCA as default dimensionality path for GBDT.
- Adversarial robustness as a Phase 1 gate.
- Public Kaggle notebook as the only portfolio surface.
- Fabricated EDA metrics before data is on disk.
- Aggressive LB chase / ensembles before Phase 1 gate and a tuned single-model floor.
- Using Accuracy, default 0.5 threshold, or calibration as competition selection criteria.

### 1.5 Environment and stack

| Choice | Decision |
| --- | --- |
| Primary environment | Local machine |
| Accelerators | CUDA GPU for GBDT when available |
| Package / env | **uv** + `pyproject.toml` (`uv-python-workflows`) |
| Default model family | LightGBM and/or XGBoost (GPU preferred); L2 logistic for simple baseline |
| Missing data (Phase 1 GBDT) | **Native NaN handling**; do not impute away informative absence by default |
| Portfolio surface | GitHub repository + README (`readme-best-practices`) |
| Notebook craft | **`better-jupyter-notebook`** only for notebook structure/content; optional **`jupytext-notebook-workflows`** for pairing |

---

## 2. Skill authority (agent vs notebook)

Skills live under `.agent/skills/` for the **agent**. Notebooks remain **reader-facing** science (`better-jupyter` §4.2): no skill lists, task IDs, or plan dumps inside `.ipynb`.

| Concern | Authoritative local skills (examples) | Where applied |
| --- | --- | --- |
| Notebook structure / O/I/A / paths | `better-jupyter-notebook` | notebooks only |
| Notebook git pairing | `jupytext-notebook-workflows` | optional tooling |
| Lifecycle gates | `tabular-ml-lifecycle` | plan + scripts |
| EDA decisions | `tabular-eda-mentorship`, `tabular-ml-visual-diagnostics` | Notebook 01 (+ graphics) |
| Cleaning | `tabular-data-cleaning` | 01 decisions → `src/.../clean.py` |
| Leakage | `tabular-data-leakage-audit` | 01 audit + pipeline rules |
| Splits / CV | `tabular-data-splitting`, `cross-validation-fold-strategies` | manifests + train folds |
| Missingness | `missing-data-strategy-framework` | preprocess policy |
| Preprocess | `tabular-ml-preprocessing` | fold-local pipelines |
| Features | `feature-engineering-tabular`, `feature-selection-optimization` | Phase 2 registry / selection |
| Baselines | `tabular-ml-baseline` | Phase 1 portfolio |
| Imbalance | `tabular-ml-imbalance-handling` | weights first; fold-local if resample |
| Metrics | `tabular-classification-metrics`, `ml-tabular-evaluation` | selection + reporting |
| Model family | `tabular-ml-model-selection` | GBDT-first tabular |
| HPO | `tabular-hpo-optimization` | Phase 2 `tune.py` |
| Error analysis | `tabular-error-analysis` | Notebook 03 |
| XAI | `tabular-xai-architecture` / `xai-tabular-ml` | light in 03 |
| Fit diagnostics | `model-fit-diagnostics` | overfit/underfit checks |
| Multi-seed | `robust-model-evaluation-multiple-seeds` | finalist lock |
| Seeds | `ml-reproducibility-seed-control` | CFG + scripts |
| Pre-flight | `ml-training-error-prevention` | before long GPU runs |
| Ensemble | `ensemble-learning-engineering` | Phase 2 only, post single-model |
| Calibration / threshold | `probability-calibration-framework`, `threshold-tuning-*` | optional; not Kaggle primary |
| Robustness | `ml-tabular-robustness-stress-test` | optional Phase 2+ |
| Outliers | `tabular-outlier-handling` | evidence-first; no blind delete |
| Data download | `kaggle-asset-integration` | Phase 0 acquire |
| Kaggle notebook platform | `kaggle-notebook-competition` | only if publishing Kaggle kernel |
| Python quality / tests | `python-clean-code`, `python-pytest-ops`, `software-testing-tdd-architecture` | `src/` + minimal tests |
| Env | `uv-python-workflows` | scaffold |
| README | `readme-best-practices` | Phase 1 gate |
| Git / public release | `corporate-git-ci-standards`, `github-public-release-sanitizer`, `ml-project-license-compliance` | when publishing |

**Notebook authoring policy:** Do not let `jupyter-notebook-best-practices` / `jupyter-notebook-engineering` / `kaggle-notebook-competition` override `better-jupyter-notebook` for local portfolio notebooks unless the user explicitly targets a Kaggle-upload kernel.

---

## 3. Architecture

### 3.1 Responsibility split

```text
Notebook  → investigate, visualize, compare, explain, decide
src/      → reusable logic
scripts/  → reproducible workflow execution
configs/  → experiment alternatives
outputs/  → metrics, predictions, models, evidence
tests/    → unit tests for pure logic (clean, split, schema)
```

Notebooks must not implement four independent copies of the full pipeline.

### 3.2 End-to-end flow

```text
data/raw/   (via kaggle download → gitignored)
   ↓
01_data_understanding.ipynb
   ↓ decisions
scripts/prepare_data.py + src/
   ↓ interim data + split manifests
02_baseline_and_feature_analysis.ipynb
   ↓ experiment definitions (configs/)
scripts/train.py | tune.py   (+ smoke pre-flight)
   ↓ outputs/runs/, outputs/hpo/
03_model_analysis.ipynb
   ↓ configs/final.yaml (+ multi-seed evidence)
scripts/evaluate.py | predict.py
   ↓
04_final_results.ipynb
```

### 3.3 Target repository layout

```text
.
├── README.md
├── pyproject.toml              # uv
├── .python-version             # optional
├── configs/
│   ├── experiments/
│   ├── tuning/
│   └── final.yaml
├── data/
│   ├── raw/                    # gitignored
│   ├── interim/
│   └── splits/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_baseline_and_feature_analysis.ipynb
│   ├── 03_model_analysis.ipynb
│   └── 04_final_results.ipynb
├── src/ieee_fraud/
│   ├── data/       # load, validate, clean, split
│   ├── features/   # preprocess, registry (Phase 2 heavy)
│   ├── models/
│   └── eval/       # metrics helpers (ROC-AUC, PR-AUC)
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── tune.py
│   ├── calibrate.py            # optional
│   ├── evaluate.py
│   ├── predict.py              # submission builder
│   └── package_model.py
├── tests/                      # minimal pytest for clean/split/schema
├── outputs/                    # gitignored
├── docs/superpowers/
│   ├── specs/
│   └── plans/
└── kaggle_competation_pages/
```

### 3.4 Path and notebook content rules

- Resolve `PROJECT_ROOT` once in Setup; use repo-relative paths (`data/raw/...`, `outputs/...`).
- Never hardcode machine-absolute home paths in notebook code, Markdown, or committed outputs.
- Kaggle platform roots (`/kaggle/input`, `/kaggle/working`) allowed only with local relative fallback.
- Every major section ends with **Observation / Interpretation / Action**.
- Action lines name technical next steps (scripts/configs), not ticket IDs or skill names.
- Notebooks must not contain skill inventories, agent meta, implementation-plan dumps, or fabricated numbers.
- Fill numeric Markdown only after Run All (or equivalent execution).

---

## 4. Notebook contents

### 4.1 `01_data_understanding.ipynb`

**Question:** What is the problem, what does the data look like, what is broken, how must we clean and split?

**Owns:** problem contract (incl. primary+secondary metrics), load/join audit, EDA, deterministic structural cleaning decisions, leakage inventory (target/proxy/time/entity/preprocess), time-aware split design, entity hypotheses (e.g. card), baseline preprocessing requirements, feature hypotheses, feature exclusion list (`TransactionID`, pure row keys).

**Must not:** train GBDT, HPO, submission, global learned impute/scale/target-encode, delete fraud-like tails without proven data error, use Accuracy as success narrative.

**Sections:** Problem Contract → Setup → Load/join/validate → Data quality / missingness → Target imbalance → Feature audit (+ ID vs feature) → Leakage + split design → Decision log (O/I/A).

**Downstream:** `scripts/prepare_data.py` implements structural clean + `data/splits/` manifests.

### 4.2 `02_baseline_and_feature_analysis.ipynb`

**Question:** What is the simplest valid baseline portfolio, and which finite experiments should scripts run?

**Owns:** split verification, minimal fold-local pipeline design, **naive + simple ML + default GBDT** definitions, missing-data policy (native-NaN vs impute for linear), feature-group hypotheses, `configs/experiments/*.yaml` matrix, HPO design (not long manual HPO), optional one smoke train, baseline comparison protocol (same folds/seeds).

**Must not:** multi-cell manual HPO loops, unrestricted feature subset search, test-set model selection, SMOTE-before-split.

**Downstream:** `scripts/train.py` (and later `tune.py`) write `outputs/runs/` and `outputs/hpo/`.

### 4.3 `03_model_analysis.ipynb`

**Question:** Which run wins, where does it fail, what do we lock?

**Owns:** comparable-run inventory, CV leaderboard (ROC-AUC + PR-AUC), ablations, fold/seed stability, multi-seed summary if run, error slices, light XAI, HPO study analysis, lock `configs/final.yaml`, submission retrain policy, optional robustness notes.

**Must not:** invent new features and refit ad hoc; retune after peeking competition test predictions quality (no labels, but no iterative LB-chasing as selection); fit calibrators/threshold grids as free-form notebook loops; accept ensemble without tuned single-model floor.

### 4.4 `04_final_results.ipynb`

**Question:** What is the locked result, evidence, limitations, and usage?

**Owns:** executive summary, methodology freeze, baseline vs final (portfolio), final ROC/PR, known failure modes, reproducibility commands, Kaggle submission notes, limitations (incl. ROC vs PR interpretation under imbalance).

**Must not:** HPO, feature reselection, repeated test evaluation to climb scores.

### 4.5 Responsibility matrix (summary)

| Activity | 01 | 02 | 03 | 04 |
| --- | --- | --- | --- | --- |
| Problem / metric contract | Primary | Ref | Ref | Summary |
| EDA + structural clean decisions | Primary | Verify | No | Report |
| Leakage + entity audit | Primary | Feature checks | Suspicious model audit | Summary |
| Time-aware split design | Primary | Verify | Comparable-runs | Report |
| Baseline portfolio + experiment matrix | No | Primary | Compare | Report |
| Train / HPO execution | No | Smoke only | Analyze artifacts | Summary |
| Error slices / XAI | Risks | Light | Primary | Summary |
| Lock final config | No | No | Primary | Report |
| Competition LB retune | Never | Never | Never | Report only |

---

## 5. Graphics plan (decision-linked)

### 5.1 Notebook 01

- Target class balance bar
- Missingness bars (top columns); identity coverage
- `TransactionDT` density; fraud rate over time bins
- Cardinality bars (card, email, ProductCD, Device, …)
- Key numeric hist / log-scale (e.g. amount-like fields)
- Class-conditioned distributions (small feature set)
- Categorical fraud-rate bars (top levels + other)
- Optional compact correlation on a small numeric subset
- Tables for memory/dtype (not decorative charts)

### 5.2 Notebook 02

- Split sanity: class rate and time ranges per split
- Baseline portfolio metric bars (prior vs simple vs GBDT) for **ROC-AUC and PR-AUC**
- ROC and PR curves on validation/OOF
- Optional feature-group experiment bars
- Optional score distribution hist

### 5.3 Notebook 03

- CV leaderboard with error bars (both primary metrics); fold strip/box plots
- ROC/PR overlays for finalists
- Optional calibration curve (diagnostic only)
- Error-slice bars (ProductCD, Device, identity missing, time bins, high-card segments)
- Tree importance / SHAP summary; few dependence plots (leakage/plausibility)
- Optional HPO history / param–score plots
- Runtime/size bars; multi-seed variance if available

### 5.4 Notebook 04

- Final metric bar (baseline portfolio vs locked model)
- Locked ROC + PR
- Optional reliability diagram
- One or two failure-slice charts carried from 03
- Optional pipeline diagram

### 5.5 Plotting constraints

- Prefer aggregates/samples on ~1.35 GB wide data; avoid huge full-data scatters.
- High-cardinality: top-k + “other”.
- V-features: block summaries or post-importance subset, not full heatmaps of hundreds of columns.
- Every material plot followed by O/I/A.

---

## 6. Data, leakage, and validation

### 6.1 Structural cleaning (pre-split, deterministic)

Allowed before split: dtype/parsing fixes, known sentinels → missing, exact-duplicate policy, known category normalization, dropping columns unavailable at prediction time if identified.

Forbidden as global pre-split fits: median/mean impute, scaling, rare-category thresholds learned from full data, target encoding, feature selection, PCA, resampling, outlier winsorization thresholds learned on full data.

### 6.2 Missing data (`missing-data-strategy-framework`)

| Setting | Phase 1 default |
| --- | --- |
| GBDT (LightGBM/XGBoost/CatBoost) | **Native NaN**; keep missing indicators when absence is informative (identity coverage) |
| Linear baselines | Fold-local impute + encode + scale inside pipeline |
| Row deletion | Avoid aggressive listwise deletion; if used, fold-local and track data loss |
| Experiments | Optional impute+indicator vs native-NaN as controlled YAML variants later |

### 6.3 Learned preprocessing

Impute, scale, encode vocabularies, clipping, selection, target encoding, and similar state must fit **only on training folds** (or train split) inside `train.py` / pipelines.

### 6.4 Leakage inventory (required in 01)

| Surface | Rule for this project |
| --- | --- |
| Direct IDs | **Never** use `TransactionID` as a model feature |
| Entity | Audit `card1`–`card6`, email, device as potential group keys; document whether group isolation is used or residual risk accepted |
| Temporal | No future-looking aggregates; history features need cutoff ≤ prediction time |
| Join | Identity left-join only on known keys; no label-derived columns |
| Preprocess | No global fit before split |
| Algorithmic | No SMOTE/target-encode/feature-select before CV; if used, fold-local |
| Evaluation | Competition **test has no public labels** — development claims use CV/OOF/holdout only; do not treat public LB as nested validation for unlimited tuning |
| Empirical checks | Prefer label-shuffle smoke and split-overlap asserts in scripts/tests |

### 6.5 Validation protocol

- Prefer **time-ordered** holdout and/or purged/embargoed time folds using `TransactionDT`.
- Do not rely on shuffle-only KFold as the sole protocol.
- If strong entity leakage is evidenced, consider group-aware folds (possibly combined with time) — decide in 01 with data evidence.
- Persist split IDs under `data/splits/`; notebooks verify, they do not invent convenience splits per cell.
- Model selection optimizes **ROC-AUC**; always log **PR-AUC** (and fold variance).
- Imbalance: prefer class weights / `scale_pos_weight` before aggressive SMOTE (`tabular-ml-imbalance-handling`).
- HPO: use nested CV or a fixed outer validation; never use competition LB or a once-peeked final holdout to search hyperparameters.

### 6.6 Identity join

Left-join identity on `TransactionID`. Missing identity is informative; preserve coverage indicators rather than silently dropping all incomplete rows without a documented reason.

---

## 7. Modeling and experiments

### 7.1 Phase 1 baseline portfolio (`tabular-ml-baseline`)

Freeze the experimental contract first (target, split, metrics, seeds, feature exclusions). Then score:

1. **Naive:** class prior / constant score floor (sanity).
2. **Simple ML:** L2 logistic (or shallow tree) with fold-local preprocess.
3. **Default tabular workhorse:** GPU LightGBM and/or XGBoost with a small documented config (native NaN).

Hold constant across portfolio: split manifest, seeds, eligible features, metric code.

Official metrics come from `scripts/train.py` artifacts (`metrics.json` with ROC-AUC + PR-AUC, fold table), not from unsaved notebook state.

Optional later: baseline model card markdown under `outputs/runs/...` (skill template).

### 7.2 Pre-flight before long GPU runs (`ml-training-error-prevention`)

Before multi-hour trains:

- Schema / dtypes / label alignment checks.
- Pipeline smoke: one tiny subset or one fold mini-run → forward metrics + artifact write.
- For trees: confirm non-constant predictions on a mini-batch and finite metric.
- Log seed, config path, data/split versions, library versions.

Go/no-go: full training only if smoke passes.

### 7.3 Phase 2 (after gate)

- Feature registry under `src/ieee_fraud/features/` (base, identity, history/agg with prediction-time cutoffs only) — `feature-engineering-tabular`.
- Finite experiment YAMLs for feature groups, weights, model families (incl. CatBoost if useful).
- Fold-local feature selection only if needed (`feature-selection-optimization`); keep a no-selection baseline.
- `scripts/tune.py` for HPO with persisted study artifacts (`tabular-hpo-optimization`).
- Multi-seed evaluation for finalists (`robust-model-evaluation-multiple-seeds`).
- **Ensembles** (`ensemble-learning-engineering`) only if a **tuned single model** is beaten with leakage-safe OOF stacking (or simple blend) and cost is acceptable; correlated multi-seed-only stacks discouraged.
- Optional robustness / adversarial later — not required for submission.
- Synthetic data / PCA: only with explicit hypothesis; not default for Phase 2.
- Submission via `predict.py` with row-count / NaN asserts; track CV vs public LB without unlimited LB-driven retuning.

### 7.4 Complexity acceptance (MPII)

Phase 2 complexity (heavy FE, HPO, ensemble) is accepted only if lift over the default-GBDT baseline is meaningful relative to training cost, inference cost, and maintenance — not a 0.0001 AUC without stability.

### 7.5 Calibration and thresholds

Competition ranking uses ROC-AUC (threshold-free). Calibration and operating-point thresholds are optional operational artifacts, executed via scripts if needed, and never used to consume the final development holdout repeatedly or to “chase” public LB as an inner loop.

---

## 8. Implementation sequence

| Step | Deliverable | Skills informing step |
| ---: | --- | --- |
| 1 | Repo scaffold: uv, gitignore, README stub, package layout, minimal tests | `uv-python-workflows`, `readme-best-practices`, `python-pytest-ops` |
| 2 | Acquire CSVs into `data/raw/` | `kaggle-asset-integration` |
| 3 | Notebook 01; execute; O/I/A from outputs | `better-jupyter-notebook`, EDA/leakage/split skills |
| 4 | `prepare_data.py` + split manifests + overlap asserts | cleaning, leakage, splitting |
| 5 | Notebook 02 + experiment YAMLs (baseline portfolio) | baseline, preprocessing, imbalance |
| 6 | Smoke + Phase 1 `train.py` runs | training-error-prevention, reproducibility |
| 7 | Phase 1 gate review (portfolio metrics + README) | evaluation, metrics |
| 8 | Phase 2 FE / HPO / multi-seed / optional ensemble | FE, HPO, ensemble, multi-seed |
| 9 | Notebook 03 lock + Notebook 04 report + submission | error analysis, XAI, storytelling light |

---

## 9. Verification checklist

### 9.1 Notebooks (better-jupyter)

- [ ] Four notebooks with clear ownership; no four parallel pipelines
- [ ] Markdown before code cells; top-to-bottom rerunnable
- [ ] Numeric claims match latest execution
- [ ] No absolute home paths in committed notebook outputs
- [ ] No skills lists / agent meta in notebook bodies

### 9.2 ML validity (tabular skills)

- [ ] Stateful preprocess only inside training folds / scripts
- [ ] Time-aware validation documented; primary metric ROC-AUC; secondary PR-AUC always logged
- [ ] `TransactionID` not used as a feature; entity leakage risks documented
- [ ] Baseline portfolio under frozen contract
- [ ] Smoke pre-flight before long GPU runs
- [ ] Phase 1 gate before aggressive LB / ensemble work
- [ ] HPO / calibration / threshold not free-form notebook loops
- [ ] Ensemble (if any) only after tuned single-model floor + OOF-safe combination

### 9.3 Engineering

- [ ] `uv` project installable; seeds reproducible
- [ ] Minimal unit tests for clean/split/schema helpers
- [ ] README can reproduce Phase 1 without agent context

---

## 10. Open items (explicit, non-blocking)

| Item | Notes |
| --- | --- |
| Exact package name | `src/ieee_fraud` locked as default unless scaffold renames |
| LightGBM vs XGBoost as first GPU default | Start with one; second as experiment YAML |
| GroupKFold by card vs pure time split | Decide in Notebook 01 with evidence |
| Git init / remote | Still optional at design time |
| Thin 03/04 after Phase 1 | Optional; full after Phase 2 |
| License / public sanitizer | Before making repo public |

---

## 11. Spec self-review

| Check | Result |
| --- | --- |
| Placeholders | Non-blocking opens in §10 only |
| Internal consistency | Flow matches better-jupyter decision layer; metrics dual-track matches competition + rare-event skills |
| Skill coverage | Core tabular + notebook + scaffold skills mapped; non-core de-scoped |
| Scope | Phase 1 gate still bounds work |
| Ambiguity | Notebook craft authority = better-jupyter; competition primary = ROC-AUC; secondary = PR-AUC |
| Contradictions | Portfolio-first vs LB-second preserved; ensemble not before single-model floor |

---

## 12. Approval

- Design approach B and phased plan: **approved by user** (2026-07-19).
- **Rev 1** skill-based revisions applied (2026-07-19); please re-confirm if any Rev 1 item is rejected.
- This document is the written design of record.
- Implementation plan: `docs/superpowers/plans/2026-07-19-ieee-cis-fraud-detection.md`.
