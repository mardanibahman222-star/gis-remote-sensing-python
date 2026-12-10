# -*- coding: utf-8 -*-
r"""
TEMUCO - WHAT IS THE REAL FR MAP MADE OF?   (diagnosis, nothing is typed in by hand)

Script 21 showed that the rebuilt FR does NOT reproduce the real FR map:
    rebuilt FR (version A) AUC 0.7489   real FR map AUC 0.8030   Spearman 0.9438
So the real map was made with another rule. This script finds out which one, using only the real FR values
saved in Figure9_TestSet_Predictions.csv (column "Frequency Ratio", 109,004 test pixels) and the 15 factors.

TEST 1  Is the real FR map ADDITIVE in classes (score = sum over factors of one value per class)?
        A linear model  real_FR ~ one-hot(classes of the 15 factors)  is fitted. R2 close to 1 = additive.
        Fine classes (20 quantile bins for continuous factors) are used, so the test does not depend on the
        class limits of Table 4.
TEST 2  Which factors need other class limits than Table 4?  For every factor the full model is refitted
        with the class limits of Table 4 and R2 is compared with the fine-class R2.
TEST 3  For every factor: correlation between the class values recovered from the real map and the FR values
        of Table 4 (rebuilt). Correlation near 1 = same FR logic, only a different weight of the factor.
TEST 4  Structure of the values of the real map (number of different values, range).

Inputs  F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv
        F:\my map\flood temuco\data\ML_Results\Figure9_TestSet_Predictions.csv
Output  F:\my map\flood temuco\Figures\Diagnosis_FR_map_R2.csv and Diagnosis_FR_map_class_values.csv
Run time about 2 minutes.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
CSV_PATH = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"
PRED_CSV = ROOT / "data" / "ML_Results" / "Figure9_TestSet_Predictions.csv"
FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

TARGET, GROUP = "Flood_3Plus_WaterFootprint", "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas",
            "Distance_major_streams", "Distance_minor_streams", "Distance_waterbodies",
            "Distance_roads", "HAND", "LULC", "NDVI", "Slope",
            "Soil_hydrologic_group", "Soil_type", "TWI"]
CATEGORICAL = {"LULC", "Soil_hydrologic_group", "Soil_type"}
ARTICLE_BINS = {"DEM": [0.55, 1.42, 3.52, 7.12], "Slope": [0.1, 1.6], "Distance_roads": [120, 414, 921, 2247],
                "Distance_major_streams": [100, 150, 200, 250], "Distance_minor_streams": [25, 50, 75, 100],
                "TWI": [4, 5.1, 7.5, 10.7], "NDVI": [-0.135, 0.21, 0.40, 0.53],
                "Average_precipitation": [1554, 1602, 1636, 1695], "Depression_areas": [0]}


def banner(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# ------------------------------------------------------------------ data (same cleaning and split as script 21)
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
y, g = df[TARGET].to_numpy(), df[GROUP].to_numpy()
_, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df, y, groups=g))

X = df[FEATURES].copy()
for c in ("Soil_type", "Soil_hydrologic_group"):
    X.loc[X[c] == -9999, c] = np.nan
mask_all = X.notna().all(axis=1).to_numpy()

pr = pd.read_csv(PRED_CSV)
assert len(pr) == len(te_idx) and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te_idx]) \
    and np.array_equal(pr[GROUP].to_numpy().astype(int), g[te_idx]), "Figure-9 file is not aligned with the split"
real = pr["Frequency Ratio"].to_numpy(float)

# ------------------------------------------------------------------ TEST 4 : values of the real map
banner("TEST 4 - VALUES OF THE REAL FR MAP (109,004 test pixels)")
ok_real = np.isfinite(real)
print("finite values:", int(ok_real.sum()), "| NaN:", int((~ok_real).sum()))
print("min %.6f  max %.6f  mean %.6f" % (np.nanmin(real), np.nanmax(real), np.nanmean(real)))
print("number of different values:", len(np.unique(np.round(real[ok_real], 9))))
print("quantiles 1/25/50/75/99 %:", np.round(np.nanpercentile(real, [1, 25, 50, 75, 99]), 4))

# rows used: test pixels with all 15 factors valid and a finite real value
sel = mask_all[te_idx] & ok_real
Xt = X.iloc[te_idx][sel].reset_index(drop=True)
r = real[sel]
print("test pixels used for the diagnosis:", int(sel.sum()))

# class limits of Table 4 are built on all valid pixels (as in your Table 4 script)
Xm = X[mask_all]


def classes_table4(name, v_all, v):
    if name == "Aspect":
        cid = np.zeros(len(v), int)
        d = v >= 0
        cid[d] = (np.floor((np.mod(v[d], 360) + 22.5) / 45).astype(int) % 8) + 1
        return cid
    if name in CATEGORICAL:
        return v.astype(int)
    if name in ARTICLE_BINS:
        cid_all = np.digitize(v_all, ARTICLE_BINS[name])
        _, cnt = np.unique(cid_all, return_counts=True)
        if np.sum(cnt >= max(1, int(len(v_all) * 0.001))) >= 2:
            return np.digitize(v, ARTICLE_BINS[name])
    edges = np.unique(np.quantile(v_all, [0.2, 0.4, 0.6, 0.8]))
    return np.digitize(v, edges)


def classes_fine(name, v_all, v, k=20):
    if name in CATEGORICAL:
        return v.astype(int)
    if name == "Aspect":
        cid = np.full(len(v), -1)
        d = v >= 0
        cid[d] = np.floor(np.mod(v[d], 360) / 18).astype(int)           # 20 sectors of 18 degrees
        return cid
    edges = np.unique(np.quantile(v_all, np.linspace(0, 1, k + 1)[1:-1]))
    return np.digitize(v, edges)


def onehot(ids_list):
    cols, names = [], []
    for f, ids in ids_list:
        u = np.unique(ids)
        for c in u[1:]:                                                 # first class is the reference
            cols.append((ids == c).astype(np.float32))
            names.append((f, c))
    return np.column_stack(cols), names


def fit_r2(ids_list):
    A, names = onehot(ids_list)
    A = np.column_stack([np.ones(len(r), np.float32), A])
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    pred = A @ coef
    r2 = 1 - np.sum((r - pred) ** 2) / np.sum((r - r.mean()) ** 2)
    return r2, coef, names


# ------------------------------------------------------------------ TEST 1
banner("TEST 1 - IS THE REAL FR MAP ADDITIVE IN CLASSES?")
fine = [(f, classes_fine(f, Xm[f].to_numpy(), Xt[f].to_numpy())) for f in FEATURES]
r2_fine, coef_fine, names_fine = fit_r2(fine)
print("R2 with FINE classes of all 15 factors      : %.5f" % r2_fine)
t4 = [(f, classes_table4(f, Xm[f].to_numpy(), Xt[f].to_numpy())) for f in FEATURES]
r2_t4, coef_t4, names_t4 = fit_r2(t4)
print("R2 with the Table 4 classes of all 15 factors: %.5f" % r2_t4)
if r2_fine > 0.99:
    print("-> the real map IS a sum of one value per class (additive). The class limits and weights can be recovered.")
else:
    print("-> the real map is NOT a plain sum of one value per class of these factors.")

# ------------------------------------------------------------------ TEST 2
banner("TEST 2 - WHICH FACTORS NEED OTHER CLASS LIMITS THAN TABLE 4?")
rows = []
for k, (f, _) in enumerate(t4):
    mixed = list(fine)
    mixed[k] = t4[k]                    # all factors fine, only factor f with Table-4 classes
    r2m, _, _ = fit_r2(mixed)
    rows.append({"Factor": f, "R2_all_fine": r2_fine, "R2_this_factor_Table4": r2m, "Loss": r2_fine - r2m})
T2 = pd.DataFrame(rows).sort_values("Loss", ascending=False)
print(T2.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
print("A large Loss means: the real map does NOT use the Table-4 classes of that factor.")
T2.to_csv(FIG / "Diagnosis_FR_map_R2.csv", index=False, float_format="%.6f", encoding="utf-8-sig")

# ------------------------------------------------------------------ TEST 3
banner("TEST 3 - CLASS VALUES OF THE REAL MAP vs FR VALUES OF TABLE 4")
# rebuilt FR of Table 4 classes from all valid pixels (version A of script 21)
yy = y[mask_all]
nf, n = yy.sum(), len(yy)
out, rows3 = [], []
for f, ids_t in t4:
    ids_all = classes_table4(f, Xm[f].to_numpy(), Xm[f].to_numpy())
    s = pd.DataFrame({"c": ids_all, "y": yy}).groupby("c")["y"].agg(["sum", "count"])
    fr = ((s["sum"] / nf) / (s["count"] / n)).to_dict()
    # class value recovered from the real map: mean of real FR over test pixels of that class, other factors averaged out
    # (exact when the real map is additive; see TEST 1)
    cls_vals = {}
    r2f, cf, nm = r2_t4, coef_t4, names_t4
    ref = np.unique(ids_t)[0]
    for (ff, c), val in zip(nm, cf[1:]):
        if ff == f:
            cls_vals[c] = val
    cls_vals[ref] = 0.0
    keys = sorted(set(cls_vals) & set(fr))
    a = np.array([cls_vals[k] for k in keys])
    b = np.array([fr[k] for k in keys])
    corr = np.corrcoef(a, b)[0, 1] if len(keys) > 2 and a.std() > 0 and b.std() > 0 else np.nan
    slope = np.polyfit(b, a, 1)[0] if len(keys) > 1 else np.nan
    rows3.append({"Factor": f, "Classes": len(keys), "Corr_realvalue_vs_FR_Table4": corr, "Scale_realvalue_per_FR": slope})
    for k in keys:
        out.append({"Factor": f, "Class": k, "Real_map_class_value_relative": cls_vals[k], "FR_Table4": fr[k]})
T3 = pd.DataFrame(rows3)
print(T3.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
pd.DataFrame(out).to_csv(FIG / "Diagnosis_FR_map_class_values.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
print("\nCorrelation near 1 and a similar scale for all factors = same FR logic, only the final combination differs.")
print("Different scales between factors = the real map weights the factors differently.")
print("\nDONE. Send me the full console output.")
