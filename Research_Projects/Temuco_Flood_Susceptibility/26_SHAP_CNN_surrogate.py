# -*- coding: utf-8 -*-
r"""
TEMUCO - SHAP FOR CNN (XGBoost surrogate)
Run this file alone. Output folder: F:\my map\flood temuco\Figures
Needs: Temuco_Flood_Susceptibility_CNN.tif. SHAP explains an XGBoost surrogate that imitates the CNN map; fidelity R2 is printed.
"""
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\my map\flood temuco")
CSV_PATH = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"
ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

TARGET = "Flood_3Plus_WaterFootprint"
GROUP = "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas",
            "Distance_major_streams", "Distance_minor_streams",
            "Distance_waterbodies", "Distance_roads", "HAND", "LULC", "NDVI",
            "Slope", "Soil_hydrologic_group", "Soil_type", "TWI"]
RANDOM_STATE = 42
N_SHAP = 3000
MODEL_NAME = "CNN (XGBoost surrogate)"
TAG = "CNN"

print("=" * 78)
print("TEMUCO - SHAP FOR", MODEL_NAME)
print("=" * 78)

# ---- data and spatial split: identical to script 03 -------------------------
df = pd.read_csv(CSV_PATH)
df = df[df[TARGET].isin([0, 1])].copy()
for c in FEATURES + ["row", "col"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[GROUP] = pd.to_numeric(df[GROUP], errors="coerce")
df = df.dropna(subset=[GROUP])
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES, how="all").copy()
df[TARGET] = df[TARGET].astype(int)
df[GROUP] = df[GROUP].astype(int)
df = df.reset_index(drop=True)

X, y, g = df[FEATURES], df[TARGET], df[GROUP]
train_idx, test_idx = next(GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=RANDOM_STATE).split(X, y, groups=g))
assert not set(g.iloc[train_idx]) & set(g.iloc[test_idx])
print("Records:", f"{len(df):,}", "| train:", f"{len(train_idx):,}",
      "| test:", f"{len(test_idx):,}")

# the same random test sample for every model (first N rows are shared)
X_pool = X.iloc[test_idx].sample(n=min(3000, len(test_idx)), random_state=RANDOM_STATE)
X_shap = X_pool.iloc[:N_SHAP]
print("Records explained:", len(X_shap))


def positive_class_matrix(sv):
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def chunked_tree_shap(model, Xi, label, chunk=25):
    explainer = shap.TreeExplainer(model)
    parts, t0, n = [], time.time(), len(Xi)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        parts.append(positive_class_matrix(
            explainer.shap_values(Xi.iloc[a:b], check_additivity=False)))
        el = time.time() - t0
        print(f"  {label}: {b}/{n} | elapsed {el/60:.1f} min | "
              f"ETA {el/b*(n-b)/60:.1f} min", flush=True)
    return np.vstack(parts)


import json
import rasterio
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error

CNN_RASTER = ML / "Temuco_Flood_Susceptibility_CNN.tif"
if not CNN_RASTER.exists():
    raise FileNotFoundError(CNN_RASTER)

print("Reading CNN susceptibility map ...")
with rasterio.open(CNN_RASTER) as src:
    arr = src.read(1, masked=True)
    h, w = arr.shape
r = df["row"].to_numpy(); c = df["col"].to_numpy()
ok = np.isfinite(r) & np.isfinite(c)
ok &= (r >= 0) & (r < h) & (c >= 0) & (c < w)
cnn = np.full(len(df), np.nan)
cnn[ok] = np.asarray(arr[r[ok].astype(int), c[ok].astype(int)].filled(np.nan), dtype=float)
cnn[(cnn == -9999) | ~np.isfinite(cnn)] = np.nan
df["CNN_score"] = cnn
print("Records with a CNN value:", f"{np.isfinite(cnn).sum():,}")

tr = df.iloc[train_idx]; tr = tr[tr["CNN_score"].notna()]
if len(tr) > 150_000:
    tr = tr.sample(n=150_000, random_state=RANDOM_STATE)
te = df.iloc[test_idx]; te = te[te["CNN_score"].notna()]
if len(te) > 30_000:
    te = te.sample(n=30_000, random_state=RANDOM_STATE)

surrogate = XGBRegressor(objective="reg:squarederror", n_estimators=400, max_depth=7,
                         learning_rate=0.04, min_child_weight=5, subsample=0.8,
                         colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=1.5,
                         tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
                         verbosity=0)
print("Training surrogate on", f"{len(tr):,}", "training-block records ...")
surrogate.fit(tr[FEATURES], tr["CNN_score"])
pred = surrogate.predict(te[FEATURES])
r2 = r2_score(te["CNN_score"], pred); mae = mean_absolute_error(te["CNN_score"], pred)
print(f"Surrogate fidelity on test blocks: R2 = {r2:.4f} | MAE = {mae:.4f}")
json.dump({"R2_test_blocks": float(r2), "MAE_test_blocks": float(mae),
           "train_records": int(len(tr)), "test_records": int(len(te))},
          open(FIG / "SHAP_CNN_Surrogate_Fidelity.json", "w"), indent=2)

Xi = X_shap.copy()
print("Computing TreeSHAP on the surrogate ...")
sv = chunked_tree_shap(surrogate, Xi, "CNN surrogate")

# ---- save, table, figures ----------------------------------------------------
assert sv.shape == Xi.shape, sv.shape
np.savez_compressed(FIG / f"SHAP_{TAG}.npz", shap=sv, X=Xi.to_numpy(),
                    features=np.array(FEATURES))

table = pd.DataFrame({
    "Feature": FEATURES,
    "Mean_ABS_SHAP": np.abs(sv).mean(axis=0),
    "Mean_SHAP": sv.mean(axis=0),
    "Share_zero_SHAP": (np.abs(sv) < 1e-9).mean(axis=0),
    "Corr_value_vs_SHAP": [
        np.corrcoef(Xi[f].fillna(Xi[f].median()), sv[:, k])[0, 1]
        if Xi[f].nunique() > 1 and sv[:, k].std() > 0 else np.nan
        for k, f in enumerate(FEATURES)],
})
table = table.sort_values("Mean_ABS_SHAP", ascending=False).reset_index(drop=True)
table.insert(0, "Rank", np.arange(1, len(table) + 1))
table.to_csv(FIG / f"SHAP_Importance_{TAG}.csv", index=False,
             float_format="%.6f", encoding="utf-8-sig")

print("\nTOP 10 FEATURES -", MODEL_NAME)
print(table.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

plt.figure(figsize=(11, 9))
shap.summary_plot(sv, Xi, max_display=15, show=False)
plt.title(f"{MODEL_NAME} - SHAP summary", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG / f"SHAP_Summary_{TAG}.png", dpi=400, bbox_inches="tight")
plt.savefig(FIG / f"SHAP_Summary_{TAG}.pdf", bbox_inches="tight")
plt.close()

plt.figure(figsize=(10, 7))
t = table.sort_values("Mean_ABS_SHAP")
plt.barh(t["Feature"], t["Mean_ABS_SHAP"])
plt.xlabel("Mean |SHAP value|")
plt.title(f"{MODEL_NAME} - mean absolute SHAP", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG / f"SHAP_Bar_{TAG}.png", dpi=400, bbox_inches="tight")
plt.close()

print("\nSaved in", FIG)
print(" - SHAP_Summary_%s.png / .pdf" % TAG)
print(" - SHAP_Bar_%s.png" % TAG)
print(" - SHAP_Importance_%s.csv" % TAG)
print(" - SHAP_%s.npz  (used by 11d_combine)" % TAG)
print("DONE.")
