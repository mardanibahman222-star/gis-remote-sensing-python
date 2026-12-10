# -*- coding: utf-8 -*-
r"""
TEMUCO - FIGURE 10: SHAP FOR RANDOM FOREST, XGBOOST AND CNN
Standalone script (needs only script 03 and script 04 outputs).

Needs:
  F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv   (has row, col, block_id)
  F:\my map\flood temuco\data\ML_Results\Temuco_Optimized_RandomForest.joblib   (script 03)
  F:\my map\flood temuco\data\ML_Results\Temuco_Optimized_XGBoost.joblib        (script 03)
  F:\my map\flood temuco\data\ML_Results\Temuco_Flood_Susceptibility_CNN.tif    (your CNN map)

Method:
  * RF and XGBoost: TreeSHAP directly on the tuned models.
  * CNN: SHAP cannot use TreeSHAP on a neural network, so an XGBoost regressor
    ("surrogate") is trained to reproduce the CNN susceptibility map from the same
    15 factors. SHAP then explains the SURROGATE. Its fidelity (R2) is reported;
    the CNN panel is only trustworthy when R2 is high.
  * All three use the SAME spatial split as script 03
    (GroupShuffleSplit, test_size=0.20, random_state=42, group=block_id)
    and the SAME randomly chosen test records.
"""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import rasterio
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\my map\flood temuco")
CSV_PATH = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"
ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

RF_MODEL = ML / "Temuco_Optimized_RandomForest.joblib"
XGB_MODEL = ML / "Temuco_Optimized_XGBoost.joblib"
CNN_RASTER = ML / "Temuco_Flood_Susceptibility_CNN.tif"

TARGET = "Flood_3Plus_WaterFootprint"
GROUP = "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas",
            "Distance_major_streams", "Distance_minor_streams",
            "Distance_waterbodies", "Distance_roads", "HAND", "LULC", "NDVI",
            "Slope", "Soil_hydrologic_group", "Soil_type", "TWI"]

RANDOM_STATE = 42
N_SHAP = 3000            # test records explained for XGBoost and the CNN surrogate (fast)
N_SHAP_RF = 300          # Random Forest TreeSHAP is very slow (659 deep trees); raise only if time allows
CHUNK = 25
MAX_SURROGATE_TRAIN = 150_000

print("=" * 78)
print("TEMUCO - SHAP FOR RF, XGBOOST AND CNN")
print("=" * 78)

for p in (CSV_PATH, RF_MODEL, XGB_MODEL, CNN_RASTER):
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")

# ---------------------------------------------------------------- 1. data ----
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
df = df.reset_index(drop=True)      # positions == script 03 positions

X, y, g = df[FEATURES], df[TARGET], df[GROUP]
train_idx, test_idx = next(GroupShuffleSplit(
    n_splits=1, test_size=0.20, random_state=RANDOM_STATE).split(X, y, groups=g))

print("Records:", f"{len(df):,}", "| train:", f"{len(train_idx):,}",
      "| test:", f"{len(test_idx):,}")
print("Train blocks:", g.iloc[train_idx].nunique(),
      "| test blocks:", g.iloc[test_idx].nunique())
assert not set(g.iloc[train_idx]) & set(g.iloc[test_idx])

X_test = X.iloc[test_idx]
X_shap = X_test.sample(n=min(N_SHAP, len(X_test)), random_state=RANDOM_STATE)
print("Records explained by SHAP: XGBoost/CNN =", len(X_shap), "| RF =", N_SHAP_RF)


def positive_class_matrix(sv):
    """SHAP array of shape (n, features) for the flood class, for any shap version."""
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def chunked_tree_shap(model, Xi, label):
    """TreeSHAP in small chunks with progress and ETA; keeps partial work visible."""
    explainer = shap.TreeExplainer(model)
    parts, t0, n = [], time.time(), len(Xi)
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        parts.append(positive_class_matrix(
            explainer.shap_values(Xi.iloc[a:b], check_additivity=False)))
        el = time.time() - t0
        eta = el / b * (n - b)
        print(f"  {label}: {b}/{n} records | elapsed {el/60:.1f} min | ETA {eta/60:.1f} min", flush=True)
    return np.vstack(parts)



def make_figure(res, path_png, path_pdf=None):
    n = len(res)
    fig = plt.figure(figsize=(7 * n, 9))
    for k, (name, (sv_, Xi_)) in enumerate(res.items(), start=1):
        plt.subplot(1, n, k)
        shap.summary_plot(sv_, Xi_, max_display=15, show=False, plot_size=None)
        plt.title(f"{name}  (n = {len(Xi_):,})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    if path_pdf:
        fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)


results = {}      # name -> (shap matrix, feature values used for colours)

# ------------------------------------------------------- 2. XGBoost (TreeSHAP)
pipe = joblib.load(XGB_MODEL)
Xi = pd.DataFrame(pipe.named_steps["imputer"].transform(X_shap), columns=FEATURES, index=X_shap.index)
print("\nSHAP for XGBoost ...")
sv = chunked_tree_shap(pipe.named_steps["model"], Xi, "XGBoost")
results["XGBoost"] = (sv, Xi)

# -------------------------------------------------------- 3. CNN via surrogate
print("\nReading CNN susceptibility map ...")
with rasterio.open(CNN_RASTER) as src:
    arr = src.read(1, masked=True)
    h, w = arr.shape
    r = df["row"].to_numpy()
    c = df["col"].to_numpy()
    ok = np.isfinite(r) & np.isfinite(c)
    ok &= (r >= 0) & (r < h) & (c >= 0) & (c < w)
    cnn = np.full(len(df), np.nan)
    ri, ci = r[ok].astype(int), c[ok].astype(int)
    vals = arr[ri, ci]
    cnn[ok] = np.asarray(vals.filled(np.nan), dtype=float)
cnn[(cnn == -9999) | ~np.isfinite(cnn)] = np.nan
df["CNN_score"] = cnn
print("Records with a CNN value:", f"{np.isfinite(cnn).sum():,}")

tr = df.iloc[train_idx]
tr = tr[tr["CNN_score"].notna()]
if len(tr) > MAX_SURROGATE_TRAIN:
    tr = tr.sample(n=MAX_SURROGATE_TRAIN, random_state=RANDOM_STATE)
te = df.iloc[test_idx]
te = te[te["CNN_score"].notna()]
if len(te) > 30_000:
    te = te.sample(n=30_000, random_state=RANDOM_STATE)

surrogate = XGBRegressor(objective="reg:squarederror", n_estimators=400, max_depth=7,
                         learning_rate=0.04, min_child_weight=5, subsample=0.8,
                         colsample_bytree=0.9, reg_alpha=0.05, reg_lambda=1.5,
                         tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
                         verbosity=0)
print("Training CNN surrogate on", f"{len(tr):,}", "training-block records ...")
surrogate.fit(tr[FEATURES], tr["CNN_score"])
pred = surrogate.predict(te[FEATURES])
r2 = r2_score(te["CNN_score"], pred)
mae = mean_absolute_error(te["CNN_score"], pred)
print(f"Surrogate fidelity on test blocks:  R2 = {r2:.4f}   MAE = {mae:.4f}")
json.dump({"R2_test_blocks": float(r2), "MAE_test_blocks": float(mae),
           "train_records": int(len(tr)), "test_records": int(len(te))},
          open(FIG / "Figure10_CNN_Surrogate_Fidelity.json", "w"), indent=2)

print("SHAP for CNN surrogate ...")
Xs = X_shap.copy()               # raw features; XGBoost handles missing values itself
sv = positive_class_matrix(shap.TreeExplainer(surrogate).shap_values(Xs))
results["CNN (XGBoost surrogate)"] = (sv, Xs)

# safety copy: CNN + XGBoost panels are saved BEFORE the slow Random Forest step
_two = {k: results[k] for k in ("CNN (XGBoost surrogate)", "XGBoost")}
make_figure(_two, FIG / "Figure10_SHAP_partial_CNN_XGBoost.png")
print("Saved partial figure (CNN + XGBoost):", FIG / "Figure10_SHAP_partial_CNN_XGBoost.png")

# ------------------------------------------- 2b. Random Forest (slowest, run last)
pipe = joblib.load(RF_MODEL)
Xr = X_shap.iloc[:N_SHAP_RF]            # first records of the SAME random test sample
Xr = pd.DataFrame(pipe.named_steps["imputer"].transform(Xr), columns=FEATURES, index=Xr.index)
print(f"\nSHAP for Random Forest on {len(Xr)} records (slow; ETA printed) ...")
sv = chunked_tree_shap(pipe.named_steps["model"], Xr, "Random Forest")
results["Random Forest"] = (sv, Xr)
results = {k: results[k] for k in ("CNN (XGBoost surrogate)", "XGBoost", "Random Forest")}

# ------------------------------------------------------------ 4. tables -------
rows = []
for name, (sv, Xi) in results.items():
    t = pd.DataFrame({
        "Model": name, "Feature": FEATURES,
        "Mean_ABS_SHAP": np.abs(sv).mean(axis=0),
        "Mean_SHAP": sv.mean(axis=0),
        "Share_zero_SHAP": (np.abs(sv) < 1e-9).mean(axis=0),
        # sign of association: correlation between feature value and its SHAP value
        "Corr_value_vs_SHAP": [
            np.corrcoef(Xi[f].fillna(Xi[f].median()), sv[:, k])[0, 1]
            if Xi[f].nunique() > 1 and sv[:, k].std() > 0 else np.nan
            for k, f in enumerate(FEATURES)],
    })
    t["Rank"] = t["Mean_ABS_SHAP"].rank(ascending=False, method="first").astype(int)
    rows.append(t.sort_values("Rank"))
imp = pd.concat(rows, ignore_index=True)
imp.to_csv(FIG / "Figure10_SHAP_Importance_All_Models.csv", index=False,
           float_format="%.6f", encoding="utf-8-sig")

print("\n" + "=" * 78)
print("TOP 10 FEATURES BY MEAN |SHAP|  (copy this block and send it to me)")
print("=" * 78)
for name in results:
    t = imp[imp.Model == name].head(10)
    print("\n" + name)
    print(t[["Rank", "Feature", "Mean_ABS_SHAP", "Corr_value_vs_SHAP",
             "Share_zero_SHAP"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nCNN surrogate fidelity: R2 = {r2:.4f}, MAE = {mae:.4f}")

# ------------------------------------------------------------ 5. one figure ------
make_figure(results, FIG / "Figure10_SHAP_Three_Models.png", FIG / "Figure10_SHAP_Three_Models.pdf")

print("\nSaved in", FIG)
for f in ("Figure10_SHAP_Three_Models.png (+ .pdf)", "Figure10_SHAP_Importance_All_Models.csv",
          "Figure10_CNN_Surrogate_Fidelity.json"):
    print(" -", f)
print("\nDONE.")
