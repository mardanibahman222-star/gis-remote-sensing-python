# -*- coding: utf-8 -*-
r"""
TEMUCO - FIND THE CLASS SCHEME OF THE REAL FR MAP, THEN RUN THE FR ABLATION WITH THAT SCHEME

What script 22 showed (your output):
  * the real FR map is almost additive in classes (R2 = 0.994 with 20 bins per factor)
  * with the coarse Table-4 classes R2 is only 0.913, the biggest loss is Slope, then TWI, NDVI, Aspect
  => the real map used FINER classes than Table 4 (or other limits) for several factors.

This script searches, factor by factor, the class scheme whose FR values best reproduce the real FR map:
  schemes tried for every continuous factor : Table 4 | quantile 5, 10, 20, 50, 100 | equal width 10, 20, 50, 100
  (categorical factors keep their codes; Aspect also: 8 directions+flat | 20 / 36 sectors)
  objective = Spearman correlation between the rebuilt FR score and the real FR map on the 109,004 test pixels
  (the FR table is built from all valid pixels = version A, as in the paper).
Then it prints the reproduction check (AUC and Spearman against the real map) and, ONLY IF the rebuilt map
reproduces the real one, the ablation: FR with 15 factors vs 11 factors (without Slope, NDVI, HAND, LULC),
for the paper version (A) and for the honest version (B: FR table from train blocks only).

IMPORTANT  the scheme is searched with the help of the real map, so this is a reconstruction. The paper must
say "FR classes as reconstructed" only if the reproduction check is passed (Spearman > 0.99 and the AUC within
0.003 of 0.8030). Otherwise nothing from this script goes into the paper.

Inputs   F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv
         F:\my map\flood temuco\data\ML_Results\Figure9_TestSet_Predictions.csv
Outputs  F:\my map\flood temuco\Figures\FR_scheme_search.csv, FR_ablation.csv
Run time 3-8 minutes.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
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
FEATURES_11 = [f for f in FEATURES if f not in ("Slope", "NDVI", "HAND", "LULC")]
CATEGORICAL = {"LULC", "Soil_hydrologic_group", "Soil_type"}
ARTICLE_BINS = {"DEM": [0.55, 1.42, 3.52, 7.12], "Slope": [0.1, 1.6], "Distance_roads": [120, 414, 921, 2247],
                "Distance_major_streams": [100, 150, 200, 250], "Distance_minor_streams": [25, 50, 75, 100],
                "TWI": [4, 5.1, 7.5, 10.7], "NDVI": [-0.135, 0.21, 0.40, 0.53],
                "Average_precipitation": [1554, 1602, 1636, 1695], "Depression_areas": [0]}
PAPER_FR_AUC = 0.8030


def banner(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# ------------------------------------------------------------------ data (same cleaning and split as scripts 21 and 22)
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
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df, y, groups=g))
is_test = np.zeros(len(df), bool)
is_test[te_idx] = True

X = df[FEATURES].copy()
for c in ("Soil_type", "Soil_hydrologic_group"):
    X.loc[X[c] == -9999, c] = np.nan
mask = X.notna().all(axis=1).to_numpy()
idx_mask = np.flatnonzero(mask)
y_m, test_m = y[idx_mask], is_test[idx_mask]
print("mask pixels:", len(idx_mask), "| test pixels in mask:", int(test_m.sum()))

pr = pd.read_csv(PRED_CSV)
assert len(pr) == len(te_idx) and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te_idx]) \
    and np.array_equal(pr[GROUP].to_numpy().astype(int), g[te_idx]), "Figure-9 file is not aligned with the split"
pos = {int(i): k for k, i in enumerate(te_idx)}
real = pr["Frequency Ratio"].to_numpy(float)[[pos[int(i)] for i in idx_mask[test_m]]]
print("real FR values on the test pixels of the mask:", len(real))

# ------------------------------------------------------------------ class schemes
V = {f: X[f].to_numpy()[idx_mask] for f in FEATURES}


def scheme_ids(f, opt):
    v = V[f]
    if f in CATEGORICAL:
        return v.astype(int)
    if f == "Aspect":
        if opt == "table4":
            cid = np.zeros(len(v), int)
            d = v >= 0
            cid[d] = (np.floor((np.mod(v[d], 360) + 22.5) / 45).astype(int) % 8) + 1
            return cid
        k = int(opt.split("_")[1])
        cid = np.full(len(v), -1)
        d = v >= 0
        cid[d] = np.floor(np.mod(v[d], 360) / (360 / k)).astype(int)
        return cid
    if opt == "table4":
        if f in ARTICLE_BINS:
            cid = np.digitize(v, ARTICLE_BINS[f])
            _, cnt = np.unique(cid, return_counts=True)
            if np.sum(cnt >= max(1, int(len(v) * 0.001))) >= 2:
                return cid
        return np.digitize(v, np.unique(np.quantile(v, [0.2, 0.4, 0.6, 0.8])))
    kind, k = opt.split("_")
    k = int(k)
    if kind == "q":
        return np.digitize(v, np.unique(np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])))
    return np.digitize(v, np.linspace(v.min(), v.max(), k + 1)[1:-1])            # equal width


def options(f):
    if f in CATEGORICAL:
        return ["codes"]
    if f == "Aspect":
        return ["table4", "sec_20", "sec_36"]
    return ["table4", "q_5", "q_10", "q_20", "q_50", "q_100", "ew_10", "ew_20", "ew_50", "ew_100"]


def fr_vector(ids, sel):
    """FR value of every mask pixel, table built from the pixels in sel; unseen class -> 1"""
    nf, n = y_m[sel].sum(), sel.sum()
    s = pd.DataFrame({"c": ids[sel], "y": y_m[sel]}).groupby("c")["y"].agg(["sum", "count"])
    fr = ((s["sum"] / nf) / (s["count"] / n)).to_dict()
    return pd.Series(ids).map(fr).fillna(1.0).to_numpy()


all_sel = np.ones(len(y_m), bool)
cache = {}


def vec(f, opt):
    if (f, opt) not in cache:
        cache[(f, opt)] = fr_vector(scheme_ids(f, opt), all_sel)
    return cache[(f, opt)]


# ------------------------------------------------------------------ greedy search
banner("SEARCH OF THE CLASS SCHEME (objective: Spearman with the real FR map on the test pixels)")
choice = {f: options(f)[0] for f in FEATURES}
cur = {f: vec(f, choice[f])[test_m] for f in FEATURES}


def score_rho(c):
    return spearmanr(np.sum([c[f] for f in FEATURES], axis=0), real).statistic


best = score_rho(cur)
print("start (all Table 4): Spearman = %.4f" % best)
log = [{"Step": 0, "Factor": "", "Option": "table4 for all", "Spearman": best}]
for p in (1, 2, 3):
    changed = False
    for f in FEATURES:
        if len(options(f)) == 1:
            continue
        trial_best, trial_opt = best, choice[f]
        for opt in options(f):
            save = cur[f]
            cur[f] = vec(f, opt)[test_m]
            rho = score_rho(cur)
            cur[f] = save
            if rho > trial_best + 1e-5:
                trial_best, trial_opt = rho, opt
        if trial_opt != choice[f]:
            choice[f] = trial_opt
            cur[f] = vec(f, trial_opt)[test_m]
            best = trial_best
            changed = True
            log.append({"Step": p, "Factor": f, "Option": trial_opt, "Spearman": best})
            print(f"  pass {p}: {f:24s} -> {trial_opt:8s} Spearman = {best:.4f}")
    if not changed:
        break
pd.DataFrame(log).to_csv(FIG / "FR_scheme_search.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
print("\nchosen scheme per factor:")
for f in FEATURES:
    print(f"  {f:24s} {choice[f]}")

# ------------------------------------------------------------------ reproduction check
banner("REPRODUCTION CHECK")
sc = np.sum([cur[f] for f in FEATURES], axis=0)
auc_mine = roc_auc_score(y_m[test_m], sc)
auc_real = roc_auc_score(y_m[test_m], real)
rho = spearmanr(sc, real).statistic
print("rebuilt FR (chosen scheme, version A) AUC : %.4f" % auc_mine)
print("real FR map                                : %.4f   (paper: %.4f)" % (auc_real, PAPER_FR_AUC))
print("Spearman rebuilt vs real                   : %.4f" % rho)
passed = rho > 0.99 and abs(auc_mine - auc_real) < 0.003
print("REPRODUCTION", "PASSED" if passed else "NOT PASSED (do not use the ablation below in the paper)")

# ------------------------------------------------------------------ ablation
banner("ABLATION  (15 factors vs 11 factors, chosen scheme)")
rows = []
train_sel = ~test_m
for ver, sel in (("A", all_sel), ("B", train_sel)):
    vecs = {f: fr_vector(scheme_ids(f, choice[f]), sel) for f in FEATURES}
    for fs_name, fs in (("15 factors", FEATURES), ("11 factors", FEATURES_11)):
        s = np.sum([vecs[f][test_m] for f in fs], axis=0)
        auc = roc_auc_score(y_m[test_m], s)
        rows.append({"Version": ver, "Factors": fs_name, "Test_AUC": auc})
        print(f"  FR version {ver}  {fs_name:11s} test AUC = {auc:.4f}")
R = pd.DataFrame(rows)
R["Reproduction_passed"] = passed
R.to_csv(FIG / "FR_ablation.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
for ver in ("A", "B"):
    a = R[(R.Version == ver) & (R.Factors == "15 factors")].Test_AUC.item()
    b = R[(R.Version == ver) & (R.Factors == "11 factors")].Test_AUC.item()
    print(f"version {ver}: drop when the 4 label-rule factors are removed = {a - b:+.4f}  ({a:.4f} -> {b:.4f})")
print("\nDONE. Send me the full console output.")
