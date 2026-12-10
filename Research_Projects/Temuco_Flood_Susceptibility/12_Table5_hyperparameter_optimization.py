# =============================================================================
# TEMUCO FLOOD SUSCEPTIBILITY
# TABLE 5 - HYPERPARAMETER OPTIMIZATION
# Random Forest and XGBoost
#
# Dataset:
# F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv
#
# Method:
# 1. Spatial train/test split using block_id
# 2. GroupKFold spatial cross-validation
# 3. RandomizedSearchCV optimization using ROC-AUC
# 4. Final evaluation on spatially independent test blocks
# 5. Export Table 5 to Word, Excel and CSV
# 6. Save optimized models
# =============================================================================

from pathlib import Path
import json
import warnings
import time
import sys

import numpy as np
import pandas as pd
import joblib

from scipy.stats import randint, uniform, loguniform

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

from xgboost import XGBClassifier

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\my map\flood temuco")

CSV_PATH = (
    ROOT
    / "data"
    / "csv_output"
    / "Temuco_Flood_15Factors.csv"
)

OUTPUT_DIR = ROOT / "Figures"
ML_DIR = ROOT / "data" / "ML_Results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ML_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Flood_3Plus_WaterFootprint"
GROUP = "block_id"

FEATURES = [
    "Aspect",
    "Average_precipitation",
    "DEM",
    "Depression_areas",
    "Distance_major_streams",
    "Distance_minor_streams",
    "Distance_waterbodies",
    "Distance_roads",
    "HAND",
    "LULC",
    "NDVI",
    "Slope",
    "Soil_hydrologic_group",
    "Soil_type",
    "TWI"
]

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 4

# Maximum number of records sampled from each spatial block
# All spatial blocks are retained in the tuning sample.
MAX_PER_BLOCK = 800

RF_ITERATIONS = 15
XGB_ITERATIONS = 18

N_JOBS_SEARCH = 1

print("=" * 85)
print("TEMUCO - TABLE 5 HYPERPARAMETER OPTIMIZATION")
print("=" * 85)

# =============================================================================
# 2. CHECK INPUT DATA
# =============================================================================

print("\n[1/10] Checking input dataset...")

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

print("Dataset loaded successfully.")
print("Original shape:", df.shape)

required_columns = FEATURES + [TARGET, GROUP]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

print("\nNumber of predictors:", len(FEATURES))

for i, feature in enumerate(FEATURES, start=1):
    print(f"{i:02d}. {feature}")

# =============================================================================
# 3. CLEAN DATA
# =============================================================================

print("\n[2/10] Cleaning dataset...")

# Keep only records with a valid binary target
df = df[df[TARGET].isin([0, 1])].copy()

# Convert predictors to numeric values
for col in FEATURES:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Convert spatial groups to numeric
df[GROUP] = pd.to_numeric(
    df[GROUP],
    errors="coerce"
)

# Remove rows without a valid spatial group
df = df.dropna(subset=[GROUP])

# Check that all predictors are not entirely missing
empty_features = [
    col for col in FEATURES
    if df[col].notna().sum() == 0
]

if empty_features:
    raise ValueError(
        f"These predictors contain no valid data: {empty_features}"
    )

# Remove infinite values
df[FEATURES] = df[FEATURES].replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove records where all predictors are missing
df = df.dropna(
    subset=FEATURES,
    how="all"
).copy()

df[TARGET] = df[TARGET].astype(int)
df[GROUP] = df[GROUP].astype(int)

X = df[FEATURES].copy()
y = df[TARGET].copy()
groups = df[GROUP].copy()

print("\nClean dataset:")
print("Number of records:", len(df))
print("Number of predictors:", len(FEATURES))
print("Number of spatial blocks:", groups.nunique())

print("\nTarget distribution:")
print(y.value_counts().sort_index())

print("\nMissing predictor values:")
print(X.isna().sum())

# =============================================================================
# 4. SPATIAL TRAIN / TEST SPLIT
# =============================================================================

print("\n[3/10] Performing spatial train/test split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

groups_train = groups.iloc[train_idx].copy()
groups_test = groups.iloc[test_idx].copy()

train_blocks = set(groups_train.unique())
test_blocks = set(groups_test.unique())

overlap = train_blocks.intersection(test_blocks)

if overlap:
    raise RuntimeError(
        "Spatial leakage detected: training and test blocks overlap."
    )

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise RuntimeError(
        "Both classes must be present in training and test datasets. "
        "The spatial split must be revised."
    )

print("\nSpatial split completed.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training blocks:", len(train_blocks))
print("Testing blocks:", len(test_blocks))

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nSpatial overlap:", len(overlap))

# =============================================================================
# 5. CREATE SPATIALLY REPRESENTATIVE TUNING SAMPLE
# =============================================================================

print("\n[4/10] Creating tuning sample...")

# Random sampling within each block retains every training block.
# Sampling is performed only on training data.

sampled_parts = []

for block_id, block_df in df.iloc[train_idx].groupby(GROUP):

    if len(block_df) > MAX_PER_BLOCK:

        sampled_block = block_df.sample(
            n=MAX_PER_BLOCK,
            random_state=RANDOM_STATE
        )

    else:
        sampled_block = block_df.copy()

    sampled_parts.append(sampled_block)

tuning_df = pd.concat(
    sampled_parts,
    ignore_index=True
)

X_tune = tuning_df[FEATURES].copy()
y_tune = tuning_df[TARGET].astype(int).copy()
groups_tune = tuning_df[GROUP].astype(int).copy()

print("Tuning sample size:", len(X_tune))
print("Tuning spatial blocks:", groups_tune.nunique())

print("\nTuning target distribution:")
print(y_tune.value_counts())

# Check GroupKFold feasibility
if groups_tune.nunique() < N_SPLITS:
    raise ValueError(
        "Not enough spatial groups for the requested GroupKFold."
    )

cv = GroupKFold(
    n_splits=N_SPLITS
)

for fold_number, (tr, va) in enumerate(
    cv.split(X_tune, y_tune, groups_tune),
    start=1
):

    train_classes = set(y_tune.iloc[tr].unique())
    valid_classes = set(y_tune.iloc[va].unique())

    if len(train_classes) != 2 or len(valid_classes) != 2:
        raise RuntimeError(
            f"Fold {fold_number} does not contain both target classes. "
            "Review the spatial blocks before tuning."
        )

    print(
        f"Fold {fold_number}: "
        f"train={len(tr):,}, "
        f"validation={len(va):,}, "
        f"validation blocks={groups_tune.iloc[va].nunique()}"
    )

# =============================================================================
# 6. RANDOM FOREST OPTIMIZATION
# =============================================================================

print("\n[5/10] Optimizing Random Forest...")

rf_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced"
            )
        )
    ]
)

rf_parameters = {
    "model__n_estimators": randint(200, 801),

    "model__max_depth": [
        None, 10, 15, 20, 25, 30, 40
    ],

    "model__min_samples_split": randint(2, 21),

    "model__min_samples_leaf": randint(1, 9),

    "model__max_features": [
        "sqrt",
        "log2",
        0.7,
        0.9
    ],

    "model__bootstrap": [
        True
    ]
}

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameters,
    n_iter=RF_ITERATIONS,
    scoring="roc_auc",
    cv=cv,
    refit=True,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS_SEARCH,
    verbose=2,
    return_train_score=True,
    error_score="raise"
)

rf_start = time.time()

rf_search.fit(
    X_tune,
    y_tune,
    groups=groups_tune
)

rf_time = time.time() - rf_start

best_rf = rf_search.best_estimator_

print("\nRandom Forest optimization completed.")
print("Best CV ROC-AUC:", rf_search.best_score_)
print("Best RF parameters:")

for key, value in rf_search.best_params_.items():
    print(f"{key}: {value}")

print("RF optimization time:", round(rf_time / 60, 2), "minutes")

# =============================================================================
# 7. XGBOOST OPTIMIZATION
# =============================================================================

print("\n[6/10] Optimizing XGBoost...")

xgb_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "model",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
                verbosity=0
            )
        )
    ]
)

xgb_parameters = {
    "model__n_estimators": randint(200, 1001),

    "model__max_depth": randint(3, 13),

    "model__learning_rate": loguniform(
        0.01,
        0.20
    ),

    "model__min_child_weight": randint(1, 11),

    "model__subsample": uniform(
        0.60,
        0.40
    ),

    "model__colsample_bytree": uniform(
        0.60,
        0.40
    ),

    "model__reg_alpha": loguniform(
        1e-4,
        10
    ),

    "model__reg_lambda": loguniform(
        1e-3,
        100
    ),

    "model__gamma": [
        0,
        0.01,
        0.05,
        0.1,
        0.2
    ]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_parameters,
    n_iter=XGB_ITERATIONS,
    scoring="roc_auc",
    cv=cv,
    refit=True,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS_SEARCH,
    verbose=2,
    return_train_score=True,
    error_score="raise"
)

xgb_start = time.time()

xgb_search.fit(
    X_tune,
    y_tune,
    groups=groups_tune
)

xgb_time = time.time() - xgb_start

best_xgb = xgb_search.best_estimator_

print("\nXGBoost optimization completed.")
print("Best CV ROC-AUC:", xgb_search.best_score_)
print("Best XGBoost parameters:")

for key, value in xgb_search.best_params_.items():
    print(f"{key}: {value}")

print("XGBoost optimization time:", round(xgb_time / 60, 2), "minutes")

# =============================================================================
# 8. REFIT BEST MODELS ON THE COMPLETE TRAINING DATA
# =============================================================================

print("\n[7/10] Refitting optimized models on full training data...")

best_rf.fit(
    X_train,
    y_train
)

best_xgb.fit(
    X_train,
    y_train
)

print("Both optimized models fitted successfully.")

# =============================================================================
# 9. INDEPENDENT SPATIAL TEST EVALUATION
# =============================================================================

print("\n[8/10] Evaluating models on independent spatial test data...")

def evaluate_model(model, X_test, y_test, model_name):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "Model": model_name,

        "ROC_AUC": roc_auc_score(
            y_test,
            probabilities
        ),

        "Accuracy": accuracy_score(
            y_test,
            predictions
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test,
            predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1_Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    }

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    return metrics, cm

rf_metrics, rf_cm = evaluate_model(
    best_rf,
    X_test,
    y_test,
    "Random Forest"
)

xgb_metrics, xgb_cm = evaluate_model(
    best_xgb,
    X_test,
    y_test,
    "XGBoost"
)

metrics_df = pd.DataFrame(
    [rf_metrics, xgb_metrics]
)

print("\nINDEPENDENT TEST RESULTS")
print("=" * 85)
print(metrics_df.to_string(index=False))

print("\nRandom Forest confusion matrix:")
print(rf_cm)

print("\nXGBoost confusion matrix:")
print(xgb_cm)

# =============================================================================
# 10. CREATE TABLE 5
# =============================================================================

print("\n[9/10] Creating Table 5...")

rf_best = rf_search.best_params_
xgb_best = xgb_search.best_params_

table5_rows = [
    {
        "Random Forest Parameter": "n_estimators",
        "Random Forest Optimum Value":
            rf_best["model__n_estimators"],

        "XGBoost Parameter": "lambda",
        "XGBoost Optimum Value":
            xgb_best["model__reg_lambda"]
    },

    {
        "Random Forest Parameter": "max_depth",
        "Random Forest Optimum Value":
            rf_best["model__max_depth"],

        "XGBoost Parameter": "alpha",
        "XGBoost Optimum Value":
            xgb_best["model__reg_alpha"]
    },

    {
        "Random Forest Parameter": "min_samples_split",
        "Random Forest Optimum Value":
            rf_best["model__min_samples_split"],

        "XGBoost Parameter": "colsample_bytree",
        "XGBoost Optimum Value":
            xgb_best["model__colsample_bytree"]
    },

    {
        "Random Forest Parameter": "min_samples_leaf",
        "Random Forest Optimum Value":
            rf_best["model__min_samples_leaf"],

        "XGBoost Parameter": "subsample",
        "XGBoost Optimum Value":
            xgb_best["model__subsample"]
    },

    {
        "Random Forest Parameter": "",
        "Random Forest Optimum Value": "",

        "XGBoost Parameter": "learning_rate",
        "XGBoost Optimum Value":
            xgb_best["model__learning_rate"]
    },

    {
        "Random Forest Parameter": "",
        "Random Forest Optimum Value": "",

        "XGBoost Parameter": "n_estimators",
        "XGBoost Optimum Value":
            xgb_best["model__n_estimators"]
    },

    {
        "Random Forest Parameter": "",
        "Random Forest Optimum Value": "",

        "XGBoost Parameter": "max_depth",
        "XGBoost Optimum Value":
            xgb_best["model__max_depth"]
    },

    {
        "Random Forest Parameter": "",
        "Random Forest Optimum Value": "",

        "XGBoost Parameter": "min_child_weight",
        "XGBoost Optimum Value":
            xgb_best["model__min_child_weight"]
    }
]

table5_df = pd.DataFrame(table5_rows)

# =============================================================================
# 11. SAVE WORD DOCUMENT
# =============================================================================

doc = Document()

section = doc.sections[0]
section.top_margin = Inches(0.65)
section.bottom_margin = Inches(0.65)
section.left_margin = Inches(0.65)
section.right_margin = Inches(0.65)

title = doc.add_heading(
    "Table 5. Optimized hyperparameters of Random Forest and XGBoost models",
    level=1
)

title.alignment = WD_ALIGN_PARAGRAPH.CENTER

paragraph = doc.add_paragraph(
    "Hyperparameters were optimized using spatial GroupKFold "
    "cross-validation and ROC-AUC scoring."
)

paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

table = doc.add_table(
    rows=1,
    cols=4
)

table.style = "Table Grid"
table.alignment = WD_TABLE_ALIGNMENT.CENTER

headers = [
    "Random Forest Parameter",
    "Optimum Value",
    "XGBoost Parameter",
    "Optimum Value"
]

for i, header in enumerate(headers):
    cell = table.rows[0].cells[i]
    cell.text = header
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    for p in cell.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        for run in p.runs:
            run.bold = True
            run.font.size = Pt(9)

for _, row in table5_df.iterrows():

    cells = table.add_row().cells

    values = [
        row["Random Forest Parameter"],
        str(row["Random Forest Optimum Value"]),
        row["XGBoost Parameter"],
        str(row["XGBoost Optimum Value"])
    ]

    for i, value in enumerate(values):

        cells[i].text = value
        cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

        for p in cells[i].paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

            for run in p.runs:
                run.font.size = Pt(9)

doc.add_paragraph()

doc.add_heading(
    "Optimization results",
    level=2
)

results_table = doc.add_table(
    rows=1,
    cols=3
)

results_table.style = "Table Grid"

for i, header in enumerate(
    ["Model", "Best CV ROC-AUC", "Independent Test ROC-AUC"]
):
    results_table.rows[0].cells[i].text = header

for model_name, cv_score, test_score in [
    (
        "Random Forest",
        rf_search.best_score_,
        rf_metrics["ROC_AUC"]
    ),
    (
        "XGBoost",
        xgb_search.best_score_,
        xgb_metrics["ROC_AUC"]
    )
]:

    cells = results_table.add_row().cells

    cells[0].text = model_name
    cells[1].text = f"{cv_score:.4f}"
    cells[2].text = f"{test_score:.4f}"

doc.add_paragraph()

doc.add_heading(
    "Methodological information",
    level=2
)

method_text = [
    f"Number of predictor variables: {len(FEATURES)}",
    f"Number of valid observations before feature imputation: {len(df)}",
    f"Number of spatial blocks: {groups.nunique()}",
    f"Spatial test proportion: {TEST_SIZE:.0%}",
    f"Spatial cross-validation folds: {N_SPLITS}",
    f"Maximum tuning observations per spatial block: {MAX_PER_BLOCK}",
    "Optimization metric: ROC-AUC",
    "Spatial grouping variable: block_id",
    "Random state: 42",
    "Missing predictor values: median imputation within each training fold"
]

for item in method_text:
    doc.add_paragraph(item, style="List Bullet")

doc.add_paragraph(
    "Note: The optimum values reported in this table were obtained "
    "from the Temuco dataset and are not copied from the reference article."
)

word_path = OUTPUT_DIR / "Table5_Temuco_Optimized_Hyperparameters.docx"

doc.save(word_path)

# =============================================================================
# 12. SAVE EXCEL AND CSV
# =============================================================================

table5_csv = OUTPUT_DIR / "Table5_Temuco_Optimized_Hyperparameters.csv"

table5_xlsx = OUTPUT_DIR / "Table5_Temuco_Optimized_Hyperparameters.xlsx"

table5_df.to_csv(
    table5_csv,
    index=False,
    encoding="utf-8-sig"
)

with pd.ExcelWriter(
    table5_xlsx,
    engine="openpyxl"
) as writer:

    table5_df.to_excel(
        writer,
        sheet_name="Table5",
        index=False
    )

    metrics_df.to_excel(
        writer,
        sheet_name="Test_Performance",
        index=False
    )

    pd.DataFrame(
        [
            {
                "Model": "Random Forest",
                "Best_CV_ROC_AUC": rf_search.best_score_,
                "Optimization_Time_Minutes": rf_time
            },
            {
                "Model": "XGBoost",
                "Best_CV_ROC_AUC": xgb_search.best_score_,
                "Optimization_Time_Minutes": xgb_time
            }
        ]
    ).to_excel(
        writer,
        sheet_name="CV_Results",
        index=False
    )

# =============================================================================
# 13. SAVE MODELS
# =============================================================================

print("\nSaving optimized models...")

rf_model_path = ML_DIR / "Temuco_Optimized_RandomForest.joblib"

xgb_model_path = ML_DIR / "Temuco_Optimized_XGBoost.joblib"

joblib.dump(
    best_rf,
    rf_model_path
)

joblib.dump(
    best_xgb,
    xgb_model_path
)

# =============================================================================
# 14. SAVE COMPLETE OPTIMIZATION REPORT
# =============================================================================

report = {
    "dataset": str(CSV_PATH),

    "number_of_predictors": len(FEATURES),

    "predictors": FEATURES,

    "valid_observations": int(len(df)),

    "number_of_spatial_blocks": int(groups.nunique()),

    "training_records": int(len(X_train)),

    "testing_records": int(len(X_test)),

    "training_blocks": int(len(train_blocks)),

    "testing_blocks": int(len(test_blocks)),

    "cross_validation_folds": N_SPLITS,

    "sampling_max_per_block": MAX_PER_BLOCK,

    "optimization_metric": "ROC-AUC",

    "random_forest": {
        "best_cv_roc_auc": float(rf_search.best_score_),

        "best_parameters": {
            k.replace("model__", ""): (
                None if v is None else
                float(v) if isinstance(v, (np.floating, float)) else
                int(v) if isinstance(v, (np.integer, int)) else
                v
            )
            for k, v in rf_search.best_params_.items()
        },

        "test_metrics": rf_metrics,

        "confusion_matrix": rf_cm.tolist(),

        "optimization_time_minutes": rf_time
    },

    "xgboost": {
        "best_cv_roc_auc": float(xgb_search.best_score_),

        "best_parameters": {
            k.replace("model__", ""): (
                None if v is None else
                float(v) if isinstance(v, (np.floating, float)) else
                int(v) if isinstance(v, (np.integer, int)) else
                v
            )
            for k, v in xgb_search.best_params_.items()
        },

        "test_metrics": xgb_metrics,

        "confusion_matrix": xgb_cm.tolist(),

        "optimization_time_minutes": xgb_time
    }
}

json_path = ML_DIR / "Table5_Hyperparameter_Optimization_Report.json"

with open(
    json_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False
    )

# Save full search results
rf_search_results = pd.DataFrame(
    rf_search.cv_results_
)

xgb_search_results = pd.DataFrame(
    xgb_search.cv_results_
)

rf_search_results.to_csv(
    ML_DIR / "RF_Hyperparameter_Search_Results.csv",
    index=False
)

xgb_search_results.to_csv(
    ML_DIR / "XGBoost_Hyperparameter_Search_Results.csv",
    index=False
)

# =============================================================================
# 15. FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 85)
print("TABLE 5 OPTIMIZATION COMPLETED")
print("=" * 85)

print("\nTABLE 5 - OPTIMUM HYPERPARAMETERS")
print(table5_df.to_string(index=False))

print("\nINDEPENDENT TEST PERFORMANCE")
print(metrics_df.to_string(index=False))

print("\nOUTPUT FILES")
print("-" * 85)

output_files = [
    word_path,
    table5_csv,
    table5_xlsx,
    rf_model_path,
    xgb_model_path,
    json_path,
    ML_DIR / "RF_Hyperparameter_Search_Results.csv",
    ML_DIR / "XGBoost_Hyperparameter_Search_Results.csv"
]

for path in output_files:
    print(f"{path}")
    print(f"Exists: {path.exists()}")

print("\nAll operations finished.")
print("=" * 85)
