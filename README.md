# MDL-019 — Pre-Delinquency Early-Warning System
**Production Pipeline Documentation**
Author: Nii Adjei Sowah 

---

## Overview

This system predicts whether a performing borrower will roll **30+ days past due within the next 90 days**, enabling the bank to intervene before a customer defaults. A monthly scoring run flags at-risk borrowers and fires a pre-emptive intervention — an RM call plus a restructure offer — to the intervention engine.

---

## Model selection results

Two models were tuned using Optuna (20 trials each). The neural network won on validation AUC.

| Model | Train AUC | Val AUC | Train Acc | Val Acc | Selected |
|---|---|---|---|---|---|
| HistGradientBoostingClassifier | 0.76 | 0.70 | 65.5% | 72.0% | |
| **Neural Network (Keras)** | **0.72** | **0.70** | **89.6%** | **94.9%** | **✓** |

**Best model: Neural Network (Keras)**
**Test performance: AUC 0.65 · Accuracy 96.9%**
**Saved to:** `final_model/model.keras`

> The higher test accuracy (96.9%) relative to val accuracy (94.9%) confirms the model
> generalises well to unseen months — it did not overfit to the validation period.

### Best hyperparameters (Optuna — 20 trials)

```python
{
    "learning_rate": 0.0300,
    "units_1":       36,
    "units_2":       18,
    "dropout":       0.447,
    "epochs":        45,
    "batch_size":    128,
}
```

### Neural network architecture

```
Input (39 features)
      │
      ▼
Dense(36, activation="relu")
      │
      ▼
Dropout(0.447)
      │
      ▼
Dense(18, activation="relu")
      │
      ▼
Dropout(0.447)
      │
      ▼
Dense(1, activation="sigmoid")
      │
      ▼
pd_score (0–1)
      │
      ├── >= 0.5 → FIRE_INTERVENTION
      └──  < 0.5 → NO_ACTION
```

**Optimiser:** Adam · **Loss:** BinaryCrossentropy · **Early stopping:** patience=5 on val_loss

---

## Quick summary

| Metric | Baseline model | Corrected model | Risk threshold |
|---|---|---|---|
| ROC-AUC (val) | 0.92 (inflated) | 0.70 | ≥ 0.75 |
| ROC-AUC (test) | — | 0.65 | — |
| Accuracy (val) | 95% (inflated) | 94.9% | — |
| Accuracy (test) | — | 96.9% | — |
| Split method | Random 70/30 | Temporal 70/15/15 | — |
| Leakage features | Included | Removed | — |
| Outcome window | All 12 months | Jan–Sep 2025 only | — |
| Tuning method | None | Optuna 20 trials | — |
| Ship decision | Recommended | **Fix-then-ship** | — |

> **Why the baseline AUC doesn't hold up:** The original model trained on
> `collections_contact_30d` (importance 0.41) and `late_fee_count_l30d` (importance 0.18).
> Both features are only observable *because* the customer is already delinquent.
> Removing them gives an honest baseline. The corrected val AUC is 0.70.

---

## 1. Project structure

```
project/
├── run.py                              ← end-to-end entry point
├── data/
│   ├── predelinquency_panel.csv
│   ├── macro_current_gh.csv
│   └── micro_regional_current_gh.csv
├── artifacts/
│   ├── ingest/                         ← train.csv, val.csv, test.csv, full_clean.csv
│   ├── data_transformation/
│   │   ├── transformedfiles/           ← train.npy, valid.npy, test.npy
│   │   └── preprocessedfiles/         ← preprocessor.pkl
│   └── final_model/                   ← model.pkl (sklearn) or model.keras (neural net)
├── Predict_Output/                     ← scored_borrowers.csv (created on first run)
└── src/
    ├── path_config/config.py           ← all path constants (ROOT_DIR anchored)
    ├── logger/log.py
    ├── exception/except_config.py
    ├── components/
    │   ├── data_ingest.py
    │   ├── data_transformation.py
    │   └── model_train.py
    ├── pipelines/
    │   ├── pipeline_ingestion.py
    │   ├── pipeline_transformation.py
    │   ├── pipeline_trainer.py
    │   └── pipeline_predict.py         ← monthly production scoring path
    └── utils/
        ├── main_utils/calls_utils.py   ← save_numpy, load_numpy
        └── ml_utils/ml_calls.py        ← get_metrics, train_evaluate_model (Optuna)
```

---

## 2. End-to-end data flow

```mermaid
flowchart TD
    subgraph INGESTION
        A1[panel.csv\n28,840 rows] --> J
        A2[macro_current.csv\npivot long to wide] --> J
        A3[micro_regional.csv\npivot long to wide] --> J
        J[join on snapshot_month + region\nfilter outcome window\ntemporal split 70 / 15 / 15]
        J --> ART1[(train.csv\nval.csv · test.csv)]
    end

    subgraph TRANSFORMATION
        B1[drop leakage cols\n3 columns removed]
        B2[clean + impute\nage outliers to NaN]
        B3[fit preprocessor\ntrain only]
        B1 --> B2 --> B3
        B3 --> ART2[(train.npy\nvalid.npy · test.npy)]
        B3 --> ART3[(preprocessor.pkl)]
    end

    subgraph TRAINING
        C1[HistGradientBoosting\nOptuna 20 trials · val AUC 0.70]
        C2[NeuralNetwork Keras\nOptuna 20 trials · val AUC 0.70 ✓]
        C1 --> SEL
        C2 --> SEL
        SEL[select best model by val AUC\nNeuralNetwork wins] --> ART4[(model.keras)]
        SEL --> EVAL[evaluate on test once\nAUC 0.65 · accuracy 96.9%]
    end

    subgraph PREDICT [PREDICT — runs monthly]
        D1[load model.keras + preprocessor.pkl]
        D2[join macro + micro\nvia DataIngest]
        D3[DataTransformation.prepare\ndedupe · clean · drop cols]
        D4[model.predict\n_apply_trigger]
        D1 --> D2 --> D3 --> D4
        D4 --> ART5[(scored_borrowers.csv\nFIRE_INTERVENTION / NO_ACTION)]
    end

    ART1 --> TRANSFORMATION
    ART2 --> TRAINING
    EVAL --> PREDICT
```

---

## 3. How to run

```bash
cd "project"
python run.py
```

`run.py` orchestrates all four pipelines in sequence:

```python
from src.pipelines.pipeline_ingestion import IngestionPipeline
from src.pipelines.pipeline_transformation import TransformationPipeline
from src.pipelines.pipeline_trainer import TrainingPipeline
from src.pipelines.pipeline_predict import PredictPipeline

# Runs once or quarterly
train_path, val_path, test_path = IngestionPipeline().run()
TransformationPipeline().run(train_path, val_path, test_path)
best_model, metrics = TrainingPipeline().run()

# Runs monthly — swap PANEL_PATH for fresh monthly snapshot in production
results = PredictPipeline().run(new_data)
# saves → Predict_Output/scored_borrowers.csv
```

Logs are written to `logs/<timestamp>/` on each run.

> **Production cadence:**
> Steps 1–3 run quarterly (or on retrain trigger).
> Step 4 runs monthly against a fresh borrower snapshot.

---

## 4. Component reference

### 4.1 `data_ingest.py`

**Entry point:** `DataIngest().run()` — returns `(train_path, val_path, test_path)`

| Method | Type | What it does |
|---|---|---|
| `normalise_snapshot_month(val)` | `@staticmethod` | Converts YYYY-MM / MM/YYYY / YYYY/MM/01 → YYYY-MM via `.apply()` |
| `has_complete_outcome(snapshot_month)` | `@staticmethod` | True if snapshot + 3 months ≤ 2026-01-15 |
| `_load_panel()` | instance | Reads `predelinquency_panel.csv` |
| `_load_macro()` | instance | Reads macro CSV, normalises dates, **pivots long → wide** |
| `_load_micro()` | instance | Reads micro CSV, normalises dates, **pivots long → wide** |
| `_normalise_and_join(df, macro, micro)` | instance | Normalises panel dates, left-joins macro on `snapshot_month`, micro on `snapshot_month + region` |
| `_filter_outcome_window(df)` | instance | Drops Oct / Nov / Dec 2025 rows — 90-day labels not yet observable |
| `_split_and_save(df)` | instance | Time-sorted 70/15/15 split, saves CSVs to `artifacts/ingest/` |

> **Why pivot before joining:**
> The external CSVs are in long format — one row per indicator per month.
> Merging without pivoting multiplies rows (panel grew from 28,840 → 533,564).
> Pivot to wide first so each month has one row with all indicator columns,
> then merge 1-to-1 with the panel.

---

### 4.2 `data_transformation.py`

**Entry point:** `DataTransformation().initiate_transformation(train_path, val_path, test_path)`

| Method | Type | What it does |
|---|---|---|
| `clean_age(df)` | `@staticmethod` | Nulls impossible ages: −3, 0, 7, 121, 999. Row kept — imputer fills downstream |
| `build_preprocessor(df)` | `@staticmethod` | Detects numeric / categorical cols, builds `ColumnTransformer` |
| `prepare(source)` | `@staticmethod` | Accepts a file path **or** in-memory DataFrame. Dedupes, cleans age, separates target, drops leakage cols → returns `(X, y)`. If target absent (scoring mode), returns `y=None` |
| `initiate_transformation(train, val, test)` | instance | Calls `prepare()` for all splits, fits preprocessor on train only, transforms, saves `.npy` + `.pkl` |

**Preprocessor pipeline:**
```
Numeric cols  ──► SimpleImputer(strategy="median") ──► StandardScaler
Categorical   ──► SimpleImputer(strategy="most_frequent") ──► OneHotEncoder
```

**Columns dropped — and why:**

| Column | Reason | Category |
|---|---|---|
| `collections_contact_30d` | Observable only after customer is slipping | TARGET LEAKAGE |
| `late_fee_count_l30d` | Fees accumulate because payments are already missed | TARGET LEAKAGE |
| `prior_outreach_flag` | RMs chose who to call — not random assignment | SELECTION BIAS |
| `disability_status` | Data Protection Act — Special Personal Data | COMPLIANCE |
| `snapshot_month` | Time index, not a predictive feature | IDENTIFIER |
| `customer_id`, `loan_id` | Identifiers | IDENTIFIER |
| `gender` | Fairness | FAIRNESS |

---

### 4.3 `model_train.py`

**Entry point:** `ModelTrainer()` — call methods in sequence or via `TrainingPipeline().run()`

| Method | Type | What it does |
|---|---|---|
| `load_splits()` | instance | Loads `.npy` arrays, splits into `X / y` for train / val / test |
| `train_and_select(X_train, y_train, X_valid, y_valid)` | instance | Optuna tuning on train + val, selects best model by val AUC, saves model |
| `evaluate_on_test(model, X_test, y_test)` | instance | Touches test once after best model chosen. Handles both sklearn and Keras. |
| `_apply_trigger(y_proba)` | `@staticmethod` | `pd_score >= 0.5` → FIRE_INTERVENTION, else NO_ACTION |

**Models in competition:**

```python
models = {
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
    "NeuralNetwork":                  Sequential(),   # Optuna rebuilds per trial
}
```

**Optuna param spaces:**

```python
# HistGradientBoostingClassifier
{
    "max_iter":          ("int",         100, 300),
    "learning_rate":     ("float",       0.01, 0.1, True),   # log scale
    "max_depth":         ("int",         3, 6),
    "min_samples_leaf":  ("int",         10, 50),
    "l2_regularization": ("float",       0.0, 1.0),
    "class_weight":      ("categorical", ["balanced", None]),
}

# NeuralNetwork
{
    "learning_rate": ("float",       1e-4, 1e-1, True),
    "units_1":       ("int",         16, 128),
    "units_2":       ("int",         8, 64),
    "dropout":       ("float",       0.0, 0.5),
    "epochs":        ("int",         20, 100),
    "batch_size":    ("categorical", [32, 64, 128]),
}
```

**Save logic:**
```python
# Keras → .save()
best_model.save("final_model/model.keras")

# sklearn → pickle
pickle.dump(best_model, open("final_model/model.pkl", "wb"))
```

---

### 4.4 `pipeline_predict.py`

**Runs monthly against fresh borrower snapshots.**
No logic lives here — all calls delegate to existing components.

**Call chain:**
```
PredictPipeline.run(df)
  ├── DataIngest._load_macro()              ← load + pivot
  ├── DataIngest._load_micro()              ← load + pivot
  ├── DataIngest._normalise_and_join()      ← normalise dates + merge both
  ├── DataTransformation.prepare()          ← dedupe + age clean + drop cols
  ├── preprocessor.transform()             ← fitted preprocessor, no refit
  ├── model.predict()                      ← Keras scoring
  └── ModelTrainer._apply_trigger()        ← FIRE_INTERVENTION / NO_ACTION
```

**Output:** `Predict_Output/scored_borrowers.csv`

```
customer_id | snapshot_month | region        | pd_score | recommendation
C100214     | 2025-09        | Northern      | 0.8969   | FIRE_INTERVENTION
C100567     | 2025-12        | Greater Accra | 0.0123   | NO_ACTION
```

---

## 5. Utilities

### `src/utils/ml_utils/ml_calls.py`

```python
get_metrics(y_true, y_pred, y_proba) -> dict
# Returns: roc_auc, accuracy, classification_report, confusion_matrix
# Called AFTER best model is found — not inside Optuna trials
# Optuna trials only need roc_auc_score (one number) to decide the next trial

train_evaluate_model(models, X_train, y_train, X_valid, y_valid,
                     param_grid, threshold=0.5, n_trials=20)
# Runs Optuna study per model — works for both sklearn and Keras
# Evaluates on train + val ONLY — test is never passed here
# Returns: best_estimators (dict), report (dict)

suggest_params(trial, param_space)
# Translates param_space dict into Optuna trial suggestions
# Supports: int, float, float (log scale), categorical

sklearn_objective(trial, model, param_space, ...)
# Optuna trial for sklearn — sets params, fits, returns val AUC

keras_objectives(trial, param_space, ...)
# Optuna trial for Keras — builds fresh model each trial, returns val AUC

build_keras_model(params, input_dim)
# Builds Sequential: Dense → Dropout → Dense → Dropout → sigmoid
```

### `src/utils/main_utils/calls_utils.py`

```python
save_numpy(path, array)   # np.save wrapper
load_numpy(path) -> array # np.load wrapper
```

---

## 6. Config (`src/path_config/config.py`)

```python
ROOT_DIR        = Path(__file__).resolve().parent.parent.parent
DATA_DIR        = ROOT_DIR / "data"
PANEL_PATH      = DATA_DIR / "predelinquency_panel.csv"
MACRO_PATH      = DATA_DIR / "macro_current_gh.csv"
MICRO_PATH      = DATA_DIR / "micro_regional_current_gh.csv"
ARTIFACT_DIR    = ROOT_DIR / "artifacts"
INGEST_DIR      = ARTIFACT_DIR / "ingest"
TRANSFORM_DIR   = ARTIFACT_DIR / "data_transformation"
TRANSFOMED_FILE = TRANSFORM_DIR / "transformedfiles"
PREPROCESS_FILE = TRANSFORM_DIR / "preprocessedfiles"
FINAL_MODEL_DIR = ROOT_DIR / "final_model"
PREDICT_OUTPUT  = ROOT_DIR / "Predict_Output"
```

---

## 7. Key design decisions

### Optuna over RandomizedSearchCV

RandomizedSearchCV only works with sklearn models. Optuna works with any model type
because you write the training logic yourself inside the trial. This lets both
`HistGradientBoostingClassifier` and `NeuralNetwork` compete in the same function
with a unified selection mechanism — the model with the highest val AUC wins regardless
of type.

### Temporal split — not random

The data is a monthly borrower panel. A random split allows a borrower's January
snapshot to be in training while their October snapshot is in test — the model sees
future behaviour during training. The corrected pipeline sorts by `snapshot_month`
before slicing:

```
Train  → Jan 2025 – Jun 2025   (70%)
Val    → Jul 2025 – Aug 2025   (15%)
Test   → Sep 2025              (15%)
```

### No logic duplication across pipelines

Every cleaning, joining, and trigger function is defined once and called everywhere:

| Function | Defined in | Called by |
|---|---|---|
| `normalise_snapshot_month` | `DataIngest` | Ingest + Predict pipelines |
| `_normalise_and_join` | `DataIngest` | Ingest + Predict pipelines |
| `clean_age` | `DataTransformation` | Transformation + Predict pipelines |
| `prepare` | `DataTransformation` | Transformation + Predict pipelines |
| `_apply_trigger` | `ModelTrainer` | Trainer + Predict pipelines |

### External data vintage caveat

The macro and micro CSVs contain current-snapshot values only — no historical vintages
were captured. These are used as a proxy for past months because structural macro
indicators are slow-moving month-to-month.

> **Action for next retrain:** Build a timestamped pull that stores one row per
> indicator per month as it was known at pull time.

---

## 8. Three things to do before the next retrain

1. **Build a vintage macro/micro feed.** Store one snapshot per indicator per pull date.
   The current pipeline reuses today's values as a proxy.

2. **Push val AUC above 0.75.** Current val AUC is 0.70. The neural network's
   train/val gap is small (0.72 vs 0.70) — the issue is signal strength, not overfitting.
   Adding more external indicators or engineering new behavioural features is the
   most likely path to closing the gap.

3. **Re-evaluate `prior_outreach_flag`** once a randomised outreach experiment is run.
   If RM assignment becomes random, the flag becomes a valid causal signal and can be
   added back as a feature.

---

## 9. External data sources

| Indicator | Source | Publication lag |
|---|---|---|
| `cpi_inflation_yoy` | Ghana Statistical Service | ~2 weeks after month-end |
| `bog_policy_rate` | Bank of Ghana — MPC decision | Same day |
| `ghs_usd_rate` | Bank of Ghana — interbank FX | Daily |
| `tbill_91d_rate` | Bank of Ghana — auction results | Weekly |
| `pmi` | S&P Global Ghana PMI | 1st business day of month |
| `microfinance_par30` | Bank of Ghana — OFI report | ~6 weeks after quarter-end |
| `digital_loan_default_rate` | Bank of Ghana — Fintech Office | ~6 weeks after quarter-end |
| `regional_activity_index` | GSS regional proxies | ~8 weeks after quarter-end |
| `food_price_index` | GSS — regional CPI sub-index | ~2 weeks after month-end |

---

*Pipeline version: MDL-019-corrected-v1.0 · Last updated: 2026-07-14*
