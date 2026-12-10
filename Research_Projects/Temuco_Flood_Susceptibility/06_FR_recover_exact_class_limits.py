# -*- coding: utf-8 -*-
r"""
TEMUCO - RECOVER THE EXACT CLASS LIMITS OF THE ORIGINAL FR MAP
Known: the ORIGINAL FR value of every class (Frequency_Ratio_Tables.csv, 9 digits) and the saved FR map on the
109,004 test pixels (Figure9_TestSet_Predictions.csv, column "Frequency Ratio").  The map is a (min-max normalised)
SUM of one original value per factor, so   map = a * sum_f FR_f(class of pixel) + b.
Script 29 put the classes at the deciles of the current pixels and got Spearman 0.9933 (not 1.0000): the true
class limits are a little different. Here the limits are moved factor by factor and edge by edge until the sum of
original values reproduces the saved map as well as possible (least squares).  If R2 reaches about 1.0000 the limits
are recovered and the FR model is reproduced EXACTLY (the original values are used, nothing is refitted).
Outputs  Figures\FR_recovered_edges.csv, FR_recovered_class_table.csv, FR_recovered_ablation.csv
"""
import sys, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
CSV = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"; ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"; FIG.mkdir(parents=True, exist_ok=True)
TARGET, GROUP = "Flood_3Plus_WaterFootprint", "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas", "Distance_major_streams", "Distance_minor_streams",
            "Distance_waterbodies", "Distance_roads", "HAND", "LULC", "NDVI", "Slope", "Soil_hydrologic_group", "Soil_type", "TWI"]
F11 = [f for f in FEATURES if f not in ("Slope", "NDVI", "HAND", "LULC")]
CAT = {"LULC", "Soil_hydrologic_group", "Soil_type"}
def banner(t): print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)
df = pd.read_csv(CSV); df = df[df[TARGET].isin([0, 1])].copy()
for c in FEATURES + [GROUP]: df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=[GROUP]); df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURES, how="all").reset_index(drop=True)
y, g = df[TARGET].astype(int).to_numpy(), df[GROUP].astype(int).to_numpy()
_, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df, y, groups=g))
is_test = np.zeros(len(df), bool); is_test[te_idx] = True
X = df[FEATURES].copy()
for c in ("Soil_type", "Soil_hydrologic_group"): X.loc[X[c] == -9999, c] = np.nan
mask = X.notna().all(axis=1).to_numpy(); idx = np.flatnonzero(mask); ym, tm = y[idx], is_test[idx]
V = {f: X[f].to_numpy()[idx] for f in FEATURES}
pr = pd.read_csv(ML / "Figure9_TestSet_Predictions.csv")
assert len(pr) == len(te_idx) and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te_idx])
pos = {int(i): k for k, i in enumerate(te_idx)}
real = pr["Frequency Ratio"].to_numpy(float)[[pos[int(i)] for i in idx[tm]]]
orig = pd.read_csv(ML / "Frequency_Ratio_Tables.csv").sort_values(["Factor", "Factor_Class"])
O = {f: grp["Frequency_Ratio"].to_numpy() for f, grp in orig.groupby("Factor")}
VT = {f: V[f][tm] for f in FEATURES}; n = len(real)

# start: deciles (quantile classes) of all valid pixels, same number of classes as the original table
edges, contrib = {}, {}
for f in FEATURES:
    k = len(O[f])
    if f in CAT:
        u = np.sort(np.unique(V[f].astype(int))); edges[f] = None
        lut = dict(zip(u, O[f])); contrib[f] = pd.Series(VT[f].astype(int)).map(lut).to_numpy()
    else:
        e = np.unique(np.quantile(V[f], np.linspace(0, 1, 11)[1:-1]))
        e = e[e > V[f].min()]                          # an edge at the minimum would make class 0 empty
        if len(e) + 1 != k:
            e5 = np.unique(np.quantile(V[f], np.linspace(0, 1, k + 1)[1:-1]))
            e5 = e5[e5 > V[f].min()]
            e = e5 if len(e5) + 1 == k else e
        while len(e) + 1 < k:                       # too few classes (many tied values): split the biggest class in two
            cid = np.digitize(V[f], e); cnt = np.bincount(cid, minlength=len(e) + 1); done = False
            for c in np.argsort(-cnt):
                vals = np.unique(V[f][cid == c])
                if len(vals) >= 2:
                    e = np.sort(np.r_[e, vals[len(vals) // 2]]); done = True; break
            if not done: break
        if len(e) + 1 != k: print("  warning: could not reach", k, "classes for", f, "(got", len(e) + 1, ")")
        edges[f] = e; contrib[f] = O[f][np.minimum(np.digitize(VT[f], e), k - 1)]
def rss_of(S):
    A = np.column_stack([S, np.ones(n)]); coef, *_ = np.linalg.lstsq(A, real, rcond=None); r = real - A @ coef
    return float(r @ r), coef
S = np.sum([contrib[f] for f in FEATURES], axis=0); cur, coef = rss_of(S); tot = float(((real - real.mean()) ** 2).sum())
print("start (deciles): R2 = %.5f | Spearman = %.5f" % (1 - cur / tot, spearmanr(S, real).statistic))
def rss_fast(Sx):   # closed form least squares with intercept
    m, sm = Sx.mean(), real.mean(); sxx = ((Sx - m) ** 2).sum()
    if sxx <= 0: return 9e18
    sxy = ((Sx - m) * (real - sm)).sum(); return float(((real - sm) ** 2).sum() - sxy * sxy / sxx)

banner("RECOVERY OF THE CLASS LIMITS (coordinate search)")
t0 = time.time()
for p in range(1, 13):
    improved = 0
    for f in [x for x in FEATURES if x not in CAT]:
        e = edges[f].copy(); k = len(O[f]); v = VT[f]; others = S - contrib[f]
        for j in range(len(e)):
            lo = e[j - 1] if j > 0 else v.min(); hi = e[j + 1] if j < len(e) - 1 else v.max()
            vv = v[(v >= lo) & (v <= hi)]
            if len(vv) < 2: continue
            cand = np.unique(np.r_[e[j], np.quantile(vv, np.linspace(0, 1, 120 if p == 1 else 60)), np.quantile(vv, np.linspace(0.4, 0.6, 40))]) if p > 1 else np.unique(np.r_[e[j], np.quantile(vv, np.linspace(0, 1, 120))])
            best = (rss_fast(others + O[f][np.minimum(np.digitize(v, e), k - 1)]), e[j])
            for c in cand:
                e2 = e.copy(); e2[j] = c
                if c <= v.min(): continue
                if j > 0 and c <= e2[j - 1]: continue
                if j < len(e2) - 1 and c >= e2[j + 1]: continue
                r_ = rss_fast(others + O[f][np.minimum(np.digitize(v, e2), k - 1)])
                if r_ < best[0] - 1e-12: best = (r_, c)
            e[j] = best[1]
        new = O[f][np.minimum(np.digitize(v, e), k - 1)]
        if not np.array_equal(e, edges[f]): improved += 1
        edges[f] = e; contrib[f] = new; S = others + new
    cur, coef = rss_of(S)
    print(f"  pass {p}: R2 = {1 - cur / tot:.6f} | Spearman = {spearmanr(S, real).statistic:.6f} | factors changed {improved} ({time.time() - t0:.0f} s)")
    if improved == 0: break

banner("REPRODUCTION OF THE REAL FR MAP")
r2 = 1 - cur / tot; rho = spearmanr(S, real).statistic; a_re, a_sv = roc_auc_score(ym[tm], S), roc_auc_score(ym[tm], real)
print("R2 = %.6f | Spearman = %.6f | AUC rebuilt %.4f | AUC saved map %.4f (Four_Model_Comparison.csv: 0.8030)" % (r2, rho, a_re, a_sv))
res = (S - S.min())
print("fit real = a*S + b : a = %.6f, b = %.6f   (a = 1/(Smax-Smin) of the whole map if the map is min-max normalised)" % tuple(coef))
print("RECOVERED (exact)" if r2 > 0.9999 else "NOT EXACT: R2 below 0.9999, so some limits are still not recovered - the numbers below are an approximation")

banner("FR ABLATION WITH THE ORIGINAL MODEL (15 vs 11 factors)")
ab = []
for nm, fs in (("15 factors", FEATURES), ("11 factors (no Slope, NDVI, HAND, LULC)", F11)):
    a = roc_auc_score(ym[tm], np.sum([contrib[f] for f in fs], axis=0)); ab.append({"Factors": nm, "Test_AUC": a, "R2_of_recovery": r2}); print(f"  {nm:42s} test AUC = {a:.4f}")
print("  drop = %.4f" % (ab[0]["Test_AUC"] - ab[1]["Test_AUC"]))
pd.DataFrame(ab).to_csv(FIG / "FR_recovered_ablation.csv", index=False, float_format="%.5f", encoding="utf-8-sig")

rows_e, rows_t = [], []
for f in FEATURES:
    k = len(O[f]); v = V[f]
    if f in CAT: ids = v.astype(int); u = np.sort(np.unique(ids)); lo = hi = None; cls = np.searchsorted(u, ids)
    else:
        e = edges[f]; cls = np.minimum(np.digitize(v, e), k - 1); lo = np.r_[v.min(), e]; hi = np.r_[e, v.max()]
        for j, x in enumerate(e): rows_e.append({"Factor": f, "Edge": j + 1, "Limit": x})
    s = pd.DataFrame({"c": cls, "y": ym}).groupby("c")["y"].agg(["sum", "count"])
    for kk, (c, r) in enumerate(s.iterrows()):
        rows_t.append({"Factor": f, "Class": kk, "Lower": (lo[c] if lo is not None else u[c]), "Upper": (hi[c] if hi is not None else u[c]),
                       "Pixels": int(r["count"]), "Flood_pixels": int(r["sum"]), "FR_original_file": O[f][kk], "FR_current_pixels": (r["sum"] / ym.sum()) / (r["count"] / len(ym))})
pd.DataFrame(rows_e).to_csv(FIG / "FR_recovered_edges.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
pd.DataFrame(rows_t).to_csv(FIG / "FR_recovered_class_table.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
print("\nsaved FR_recovered_edges.csv, FR_recovered_class_table.csv, FR_recovered_ablation.csv in", FIG)
print("DONE. Send me the full console output and the file FR_recovered_class_table.csv")
