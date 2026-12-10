# -*- coding: utf-8 -*-
r"""
TEMUCO - ROBUSTNESS CHECKS (all numbers come from YOUR data; nothing is typed in by hand)

PART A  Block-bootstrap 95 % confidence intervals of the test AUC of all four models
        (RF, XGBoost, CNN, FR) + paired difference XGBoost - RF, using the saved test predictions
        of Figure 9 (same 109,004 test pixels). Whole spatial blocks are resampled, so the
        spatial dependence inside a block is respected.
PART B  Ablation: RF and XGBoost retrained with the SAME hyper-parameters (Table 5) and the SAME
        spatial split, in two versions:
          15 factors            (sanity check: must reproduce 0.9102 / 0.9128)
          11 factors            (without Slope, NDVI, HAND, LULC = the four factors used in the label rule)
PART C  XGBoost (Table 5 parameters) on 5 different random spatial splits, 15 vs 11 factors
        (shows how much the single split of the paper matters).

Inputs
  F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv
  F:\my map\flood temuco\data\ML_Results\Figure9_TestSet_Predictions.csv      (made by the Figure 9 script)
  F:\my map\flood temuco\data\ML_Results\Temuco_Optimized_RandomForest.joblib
  F:\my map\flood temuco\data\ML_Results\Temuco_Optimized_XGBoost.joblib
Outputs (F:\my map\flood temuco\Figures)
  Robustness_A_AUC_bootstrap_CI.csv
  Robustness_B_ablation_test_AUC.csv
  Robustness_C_repeated_splits_XGBoost.csv

Run time: Part A about 3-6 min, Part B 10-30 min (the RF), Part C about 5 min.
Set RUN_B = False or RUN_C = False below to skip a part.
"""
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\my map\flood temuco")
CSV_PATH = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"
ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)
PRED_CSV = ML / "Figure9_TestSet_Predictions.csv"

TARGET, GROUP = "Flood_3Plus_WaterFootprint", "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas",
            "Distance_major_streams", "Distance_minor_streams", "Distance_waterbodies",
            "Distance_roads", "HAND", "LULC", "NDVI", "Slope",
            "Soil_hydrologic_group", "Soil_type", "TWI"]
LABEL_RULE_FACTORS = ["Slope", "NDVI", "HAND", "LULC"]
FEATURES_11 = [f for f in FEATURES if f not in LABEL_RULE_FACTORS]
MODELS = ["Random Forest", "XGBoost", "CNN", "Frequency Ratio"]

N_BOOT = 1000
SEED = 42
RUN_A, RUN_B, RUN_C = True, True, True
REPEAT_SEEDS = [1, 2, 3, 4, 5]

def banner(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)

# ------------------------------------------------------------------ data (same cleaning as script 03)
banner("LOADING DATA")
df = pd.read_csv(CSV_PATH)
df = df[df[TARGET].isin([0, 1])].copy()
for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[GROUP] = pd.to_numeric(df[GROUP], errors="coerce")
df = df.dropna(subset=[GROUP])
df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES, how="all").copy()
df[TARGET] = df[TARGET].astype(int)
df[GROUP] = df[GROUP].astype(int)
df = df.reset_index(drop=True)
X, y, g = df[FEATURES], df[TARGET], df[GROUP]
print("records:", len(df), "| blocks:", g.nunique(), "| flood share: %.1f %%" % (y.mean() * 100))

tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(X, y, groups=g))
print("paper split -> train", len(tr_idx), "| test", len(te_idx), "| test blocks", g.iloc[te_idx].nunique())

# ------------------------------------------------------------------ PART A
if RUN_A:
    banner("PART A - BLOCK-BOOTSTRAP CONFIDENCE INTERVALS (test set of the paper)")
    if not PRED_CSV.exists():
        raise FileNotFoundError(f"Run the Figure 9 script first: {PRED_CSV}")
    pr = pd.read_csv(PRED_CSV)
    need = ["Observed_Flood", GROUP] + MODELS
    miss = [c for c in need if c not in pr.columns]
    if miss:
        raise ValueError(f"Columns missing in {PRED_CSV.name}: {miss}")
    yt = pr["Observed_Flood"].to_numpy().astype(int)
    bl = pr[GROUP].to_numpy().astype(int)
    S = {m: pr[m].to_numpy(float) for m in MODELS}
    ub = np.unique(bl)
    idx_by_block = {b: np.flatnonzero(bl == b) for b in ub}
    point = {m: roc_auc_score(yt, S[m]) for m in MODELS}
    print("test pixels:", len(yt), "| test blocks:", len(ub))
    for m in MODELS:
        print(f"  point AUC {m:16s} {point[m]:.4f}")

    rng = np.random.default_rng(SEED)
    boot = {m: [] for m in MODELS}
    diff_xr, diff_xc, diff_rc = [], [], []
    t0 = time.time()
    for k in range(N_BOOT):
        pick = rng.choice(ub, size=len(ub), replace=True)
        ii = np.concatenate([idx_by_block[b] for b in pick])
        yy = yt[ii]
        if yy.min() == yy.max():
            continue
        a = {m: roc_auc_score(yy, S[m][ii]) for m in MODELS}
        for m in MODELS:
            boot[m].append(a[m])
        diff_xr.append(a["XGBoost"] - a["Random Forest"])
        diff_xc.append(a["XGBoost"] - a["CNN"])
        diff_rc.append(a["Random Forest"] - a["CNN"])
        if (k + 1) % 100 == 0:
            print(f"   bootstrap {k + 1}/{N_BOOT} ({time.time() - t0:.0f} s)")

    rows = []
    for m in MODELS:
        b = np.array(boot[m])
        rows.append({"Item": m, "Test_AUC": point[m], "CI95_low": np.percentile(b, 2.5),
                     "CI95_high": np.percentile(b, 97.5), "Bootstrap_n": len(b)})
    for name, d, p in (("XGBoost minus Random Forest", diff_xr, point["XGBoost"] - point["Random Forest"]),
                       ("XGBoost minus CNN", diff_xc, point["XGBoost"] - point["CNN"]),
                       ("Random Forest minus CNN", diff_rc, point["Random Forest"] - point["CNN"])):
        d = np.array(d)
        rows.append({"Item": name, "Test_AUC": p, "CI95_low": np.percentile(d, 2.5),
                     "CI95_high": np.percentile(d, 97.5), "Bootstrap_n": len(d)})
    A = pd.DataFrame(rows)
    A.to_csv(FIG / "Robustness_A_AUC_bootstrap_CI.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    print("\nRESULT A (95 % interval over test blocks)")
    print(A.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("A difference whose interval contains 0 is NOT a reliable difference.")

# ------------------------------------------------------------------ PART B
if RUN_B:
    banner("PART B - ABLATION WITH THE PAPER SPLIT (same hyper-parameters as Table 5)")
    rf0 = joblib.load(ML / "Temuco_Optimized_RandomForest.joblib")
    xg0 = joblib.load(ML / "Temuco_Optimized_XGBoost.joblib")
    rows = []
    ytr, yte = y.iloc[tr_idx], y.iloc[te_idx]
    for fs_name, fs in (("15 factors", FEATURES), ("11 factors (no Slope, NDVI, HAND, LULC)", FEATURES_11)):
        for name, base in (("Random Forest", rf0), ("XGBoost", xg0)):
            t0 = time.time()
            m = clone(base)
            m.fit(X.iloc[tr_idx][fs], ytr)
            p = m.predict_proba(X.iloc[te_idx][fs])[:, 1]
            auc = roc_auc_score(yte, p)
            rows.append({"Factors": fs_name, "Model": name, "Test_AUC": auc, "n_factors": len(fs)})
            print(f"  {fs_name:44s} {name:14s} AUC = {auc:.4f}  ({time.time() - t0:.0f} s)")
    B = pd.DataFrame(rows)
    B.to_csv(FIG / "Robustness_B_ablation_test_AUC.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    print("\nRESULT B")
    print(B.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("Check: the 15-factor rows must be close to 0.9102 (RF) and 0.9128 (XGBoost).")

# ------------------------------------------------------------------ PART C
if RUN_C:
    banner("PART C - XGBOOST ON 5 OTHER SPATIAL SPLITS")
    xg0 = joblib.load(ML / "Temuco_Optimized_XGBoost.joblib")
    rows = []
    for seed in REPEAT_SEEDS:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(X, y, groups=g))
        if y.iloc[b].nunique() < 2:
            continue
        r = {"Split_seed": seed, "Test_blocks": g.iloc[b].nunique(), "Test_records": len(b)}
        for fs_name, fs in (("AUC_15_factors", FEATURES), ("AUC_11_factors", FEATURES_11)):
            m = clone(xg0)
            m.fit(X.iloc[a][fs], y.iloc[a])
            r[fs_name] = roc_auc_score(y.iloc[b], m.predict_proba(X.iloc[b][fs])[:, 1])
        rows.append(r)
        print(f"  seed {seed}: 15 factors {r['AUC_15_factors']:.4f} | 11 factors {r['AUC_11_factors']:.4f}")
    C = pd.DataFrame(rows)
    C.to_csv(FIG / "Robustness_C_repeated_splits_XGBoost.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    print("\nRESULT C")
    print(C.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("mean 15 factors: %.4f (sd %.4f) | mean 11 factors: %.4f (sd %.4f)" % (
        C.AUC_15_factors.mean(), C.AUC_15_factors.std(), C.AUC_11_factors.mean(), C.AUC_11_factors.std()))

print("\nDONE. Send me the full console output. I will write the text only from these numbers.")
