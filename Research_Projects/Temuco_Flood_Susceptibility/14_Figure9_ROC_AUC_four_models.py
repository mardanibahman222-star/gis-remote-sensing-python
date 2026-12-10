# -*- coding: utf-8 -*-

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    auc,
    accuracy_score
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

ROOT = Path(r"F:\my map\flood temuco")
DATA = ROOT / "data"
ML = DATA / "ML_Results"
FIGURES = ROOT / "Figures"

FIGURES.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA / "csv_output" / "Temuco_Flood_15Factors.csv"

RASTERS = {
    "Random Forest": ML / "Temuco_Flood_Susceptibility_RF.tif",
    "XGBoost": ML / "Temuco_Flood_Susceptibility_XGBoost.tif",
    "CNN": ML / "Temuco_Flood_Susceptibility_CNN.tif",
    "Frequency Ratio": ML / "Temuco_Flood_Susceptibility_FR.tif"
}

TARGET = "Flood_3Plus_WaterFootprint"
GROUP_COL = "block_id"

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

# ============================================================
# 1. LOAD AND CLEAN DATA
# ============================================================

print("=" * 75)
print("FIGURE 9 - ROC CURVES FOR FOUR MODELS")
print("=" * 75)

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required_columns = (
    FEATURES
    + [TARGET, GROUP_COL, "row", "col"]
)

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing CSV columns: {missing_columns}"
    )

print("\nOriginal CSV records:", len(df))

# Convert relevant columns to numeric
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Replace infinite values
df = df.replace([np.inf, -np.inf], np.nan)

# Keep records with valid target and spatial group
df = df.dropna(subset=[TARGET, GROUP_COL])

# Keep binary target values only
df = df[df[TARGET].isin([0, 1])].copy()

# Keep records with at least one available predictor
df = df.dropna(subset=FEATURES, how="all")

# Valid raster coordinates are essential
df = df.dropna(subset=["row", "col"])

df["row"] = df["row"].astype(int)
df["col"] = df["col"].astype(int)
df[TARGET] = df[TARGET].astype(int)
df[GROUP_COL] = df[GROUP_COL].astype(int)

print("Clean records:", len(df))
print("Flood records:", int((df[TARGET] == 1).sum()))
print("Non-flood records:", int((df[TARGET] == 0).sum()))
print("Spatial blocks:", df[GROUP_COL].nunique())

# ============================================================
# 2. REPRODUCE THE SPATIAL TRAIN/TEST SPLIT
# ============================================================

print("\n" + "=" * 75)
print("REPRODUCING SPATIAL TEST SET")
print("=" * 75)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        df[TARGET],
        groups=df[GROUP_COL]
    )
)

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

train_blocks = set(train_df[GROUP_COL].unique())
test_blocks = set(test_df[GROUP_COL].unique())

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Training blocks:", len(train_blocks))
print("Testing blocks:", len(test_blocks))
print("Spatial overlap:", len(train_blocks.intersection(test_blocks)))

if train_blocks.intersection(test_blocks):
    raise RuntimeError("Spatial leakage: train/test blocks overlap.")

y_test = test_df[TARGET].to_numpy()

if len(np.unique(y_test)) != 2:
    raise RuntimeError(
        "The test set does not contain both target classes."
    )

# ============================================================
# 3. EXTRACT FOUR RASTER SCORES AT TEST LOCATIONS
# ============================================================

print("\n" + "=" * 75)
print("EXTRACTING MODEL SCORES")
print("=" * 75)

rows = test_df["row"].to_numpy()
cols = test_df["col"].to_numpy()

predictions = test_df[
    ["point_id", "row", "col", GROUP_COL, TARGET]
].copy()

model_scores = {}
valid_common = np.ones(len(test_df), dtype=bool)

for model_name, raster_path in RASTERS.items():

    print(f"\nReading {model_name}...")

    if not raster_path.exists():
        raise FileNotFoundError(
            f"Raster not found: {raster_path}"
        )

    with rasterio.open(raster_path) as src:

        if np.any(rows < 0) or np.any(rows >= src.height):
            raise ValueError(
                f"Invalid row indices for {model_name}"
            )

        if np.any(cols < 0) or np.any(cols >= src.width):
            raise ValueError(
                f"Invalid column indices for {model_name}"
            )

        # Read only the values at test pixel locations
        raster_values = src.read(1, masked=True)

        extracted = raster_values[rows, cols]

        scores = np.asarray(
            extracted.filled(np.nan),
            dtype=np.float64
        )

        valid = (
            np.isfinite(scores)
            & (scores != -9999)
        )

        valid_common &= valid

        model_scores[model_name] = scores

        print("Extracted test scores:", len(scores))
        print("Valid scores:", int(valid.sum()))

# Use exactly the same test records for all four models
print("\nCommon valid test records:", int(valid_common.sum()))

if valid_common.sum() == 0:
    raise RuntimeError("No common valid test records.")

y_common = y_test[valid_common]

if len(np.unique(y_common)) != 2:
    raise RuntimeError(
        "Common test records do not contain both classes."
    )

for model_name in model_scores:
    model_scores[model_name] = model_scores[model_name][valid_common]

predictions = predictions.loc[valid_common].copy()

# ============================================================
# 4. CALCULATE ROC CURVES AND AUC
# ============================================================

print("\n" + "=" * 75)
print("ROC-AUC RESULTS")
print("=" * 75)

results = []
roc_data = {}

for model_name, scores in model_scores.items():

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            f"Invalid score values remain for {model_name}"
        )

    fpr, tpr, thresholds = roc_curve(
        y_common,
        scores
    )

    model_auc = auc(fpr, tpr)

    roc_data[model_name] = {
        "fpr": fpr,
        "tpr": tpr,
        "auc": model_auc
    }

    results.append({
        "Model": model_name,
        "ROC_AUC": model_auc,
        "Test_Records": len(y_common),
        "Flood_Test_Records": int((y_common == 1).sum()),
        "NonFlood_Test_Records": int((y_common == 0).sum())
    })

    print(f"{model_name:20s} AUC = {model_auc:.6f}")

results_df = pd.DataFrame(results)

# ============================================================
# 5. CREATE FIGURE 9
# ============================================================

print("\nCreating Figure 9...")

plt.figure(figsize=(9, 8))

line_styles = {
    "Random Forest": "-",
    "XGBoost": "--",
    "CNN": "-.",
    "Frequency Ratio": ":"
}

for model_name, result in roc_data.items():

    plt.plot(
        result["fpr"],
        result["tpr"],
        linestyle=line_styles[model_name],
        linewidth=2.3,
        label=f"{model_name} (AUC = {result['auc']:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.2,
    label="Random classifier"
)

plt.xlim(0, 1)
plt.ylim(0, 1.02)

plt.xlabel(
    "False Positive Rate",
    fontsize=13
)

plt.ylabel(
    "True Positive Rate",
    fontsize=13
)

plt.title(
    "ROC Curves of Four Flood Susceptibility Models",
    fontsize=14,
    fontweight="bold"
)

plt.legend(
    loc="lower right",
    fontsize=10,
    frameon=True
)

plt.grid(
    True,
    linestyle=":",
    linewidth=0.7,
    alpha=0.7
)

plt.tight_layout()

figure_path = FIGURES / "Figure9_ROC_Four_Models.png"

plt.savefig(
    figure_path,
    dpi=600,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 6. SAVE RESULTS
# ============================================================

results_csv = FIGURES / "Figure9_ROC_AUC_Results.csv"

results_df.to_csv(
    results_csv,
    index=False,
    float_format="%.6f"
)

predictions["Observed_Flood"] = y_common

for model_name, scores in model_scores.items():
    predictions[model_name] = scores

predictions_path = (
    ML / "Figure9_TestSet_Predictions.csv"
)

predictions.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 7. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FIGURE 9 COMPLETED")
print("=" * 75)

print("\nAUC TABLE:")
print(results_df.to_string(index=False))

print("\nSaved files:")
print("Figure:", figure_path)
print("AUC table:", results_csv)
print("Test predictions:", predictions_path)

print("\nNumber of common test records:", len(y_common))
print("Flood test records:", int((y_common == 1).sum()))
print("Non-flood test records:", int((y_common == 0).sum()))

print("\nIMPORTANT:")
print(
    "These ROC results are scientifically independent only if "
    "all four susceptibility maps were generated without using "
    "the held-out test labels."
)

print("\nPROCESS FINISHED.")
