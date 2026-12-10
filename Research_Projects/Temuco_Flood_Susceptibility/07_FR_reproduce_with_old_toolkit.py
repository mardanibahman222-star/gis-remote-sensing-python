# -*- coding: utf-8 -*-
r"""
TEMUCO - REPRODUCE THE ORIGINAL FR MODEL WITH THE METHOD OF YOUR OLD TOOLKIT (common.py: fr_edges / fit_fr / score_fr)
Your code file shows how the first FR map was made:
    edges  = np.unique(np.quantile(TRAIN values, 10 classes))            (continuous factors; categorical keep their codes)
    FR     = (flood share of the class) / (area share of the class)      fitted on the TRAINING pixels only
    score  = sum of the FR values of the classes (unseen class -> 0), then min-max normalised   ("Normalized FR")
So the table population = TRAIN pixels. Script 27 tried "train pixels with all 15 factors valid" and was close but not
exact. Here the exact definition of the population is searched (which pixels are in the table, how the totals are
counted, soil -9999 as a class or not). A variant is accepted when every class FR equals the ORIGINAL file within 1e-6.
Then: reproduction of the saved FR map + the FR ablation (15 vs 11 factors) with the tables of the original method.
Outputs  Figures\FR_toolkit_variants.csv, FR_toolkit_class_table.csv, FR_toolkit_ablation.csv
"""
import sys, warnings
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
raw = pd.read_csv(CSV); raw = raw[raw[TARGET].isin([0, 1])].copy()
for c in FEATURES + [GROUP]: raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=[GROUP]); raw[FEATURES] = raw[FEATURES].replace([np.inf, -np.inf], np.nan)
raw = raw.dropna(subset=FEATURES, how="all").reset_index(drop=True)
y, g = raw[TARGET].astype(int).to_numpy(), raw[GROUP].astype(int).to_numpy()
tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(raw, y, groups=g))
train = np.zeros(len(raw), bool); train[tr_idx] = True; test = ~train
pr = pd.read_csv(ML / "Figure9_TestSet_Predictions.csv")
assert len(pr) == len(te_idx) and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te_idx])
real_full = np.full(len(raw), np.nan); real_full[te_idx] = pr["Frequency Ratio"].to_numpy(float)
orig = pd.read_csv(ML / "Frequency_Ratio_Tables.csv").sort_values(["Factor", "Factor_Class"])
O = {f: grp["Frequency_Ratio"].to_numpy() for f, grp in orig.groupby("Factor")}
print("rows:", len(raw), "| train rows:", int(train.sum()), "| test rows:", int(test.sum()))
nan_counts = {f: int(raw[f].isna().sum()) for f in FEATURES}; s9999 = {f: int((raw[f] == -9999).sum()) for f in ("Soil_type", "Soil_hydrologic_group")}
print("NaN per factor (nonzero only):", {k: v for k, v in nan_counts.items() if v}, "| -9999 in soil:", s9999)

def table(f, pop, total_mode, edge_pop, keep9999, q):
    v = raw[f].to_numpy(float).copy(); ok = ~np.isnan(v)
    if f in ("Soil_type", "Soil_hydrologic_group") and not keep9999: ok &= v != -9999
    rows = pop & ok
    if f in CAT: ids = v[rows].astype(int); edges = None
    else:
        ev = v[edge_pop & ok]; edges = np.unique(np.quantile(ev, np.linspace(0, 1, q + 1)[1:-1])); ids = np.digitize(v[rows], edges)
    if total_mode == "valid": n, nf = rows.sum(), y[rows].sum()
    else: n, nf = pop.sum(), y[pop].sum()
    t = pd.DataFrame({"c": ids, "y": y[rows]}).groupby("c")["y"].agg(["sum", "count"])
    t["FR"] = (t["sum"] / nf) / (t["count"] / n)
    if keep9999 and f in ("Soil_type", "Soil_hydrologic_group"): t = t[t.index != -9999]
    return t, edges

variants = []
for pn, pop in (("train rows", train), ("all rows", np.ones(len(raw), bool))):
    for tm in ("all", "valid"):
        for ep_n, ep in (("edges train", train), ("edges all", np.ones(len(raw), bool))):
            for k9 in (False, True): variants.append((f"pop={pn} | totals={tm} | {ep_n} | soil -9999 class={k9}", pop, tm, ep, k9))
banner("EVERY VARIANT vs THE ORIGINAL TABLE (max |FR - original|, smaller is better)")
res = []
for vn, pop, tm, ep, k9 in variants:
    row = {"Variant": vn}; ok_all = True
    for f in FEATURES:
        best = 9e9
        for q in ((10, 5, 20) if f not in CAT else (0,)):
            t, e = table(f, pop, tm, ep, k9, q)
            if len(t) == len(O[f]): best = min(best, float(np.max(np.abs(t["FR"].to_numpy() - O[f]))))
        row[f] = best
    row["max_over_factors"] = max(row[f] for f in FEATURES); res.append(row)
R = pd.DataFrame(res).sort_values("max_over_factors"); R.to_csv(FIG / "FR_toolkit_variants.csv", index=False, float_format="%.3e", encoding="utf-8-sig")
print(R[["Variant", "LULC", "Soil_type", "Slope", "DEM", "max_over_factors"]].head(8).to_string(index=False, float_format=lambda a: f"{a:.2e}"))
bv = R.iloc[0]; print("\nBEST VARIANT:", bv["Variant"], "| max difference over all 15 factors: %.2e" % bv["max_over_factors"])
match = bv["max_over_factors"] < 1e-6
print("EXACT REPRODUCTION OF THE ORIGINAL TABLES" if match else "NOT EXACT: the population of the original table is still different; send me this output")
vn, pop, tm, ep, k9 = [v for v in variants if v[0] == bv["Variant"]][0]

banner("FR MAP AND ABLATION WITH THE TABLES OF THE BEST VARIANT (class FR from the training pixels, as in the toolkit)")
def score(fs):
    s = np.zeros(len(raw))
    for f in fs:
        best = None
        for q in ((10, 5, 20) if f not in CAT else (0,)):
            t, e = table(f, pop, tm, ep, k9, q)
            if len(t) == len(O[f]): best = (t, e); break
        t, e = best; v = raw[f].to_numpy(float)
        ids = np.where(np.isnan(v), -99999, v.astype(float))
        cls = ids.astype(int) if e is None else np.digitize(np.nan_to_num(v), e)
        cls[np.isnan(v)] = -99999
        s += pd.Series(cls).map(t["FR"]).fillna(0).to_numpy()
    return s
S15 = score(FEATURES); S11 = score(F11)
tt = test & ~np.isnan(real_full)
print("Spearman (rebuilt vs saved FR map) on the test rows: %.5f" % spearmanr(S15[tt], real_full[tt]).statistic)
print("AUC rebuilt %.4f | AUC saved map %.4f | Four_Model_Comparison.csv 0.8030" % (roc_auc_score(y[tt], S15[tt]), roc_auc_score(y[tt], real_full[tt])))
rows = []
for nm, s in (("15 factors", S15), ("11 factors (no Slope, NDVI, HAND, LULC)", S11)):
    a = roc_auc_score(y[test], s[test]); rows.append({"Factors": nm, "Test_AUC": a, "Variant": vn, "Exact": bool(match)}); print(f"  {nm:42s} test AUC = {a:.4f}")
print("  drop = %.4f" % (rows[0]["Test_AUC"] - rows[1]["Test_AUC"]))
pd.DataFrame(rows).to_csv(FIG / "FR_toolkit_ablation.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
out = []
for f in FEATURES:
    for q in ((10, 5, 20) if f not in CAT else (0,)):
        t, e = table(f, pop, tm, ep, k9, q)
        if len(t) == len(O[f]): break
    v = raw[f].to_numpy(float); ev = v[ep & ~np.isnan(v)]
    lo = np.r_[ev.min(), e] if e is not None else None; hi = np.r_[e, ev.max()] if e is not None else None
    for k, (c, r) in enumerate(t.iterrows()):
        out.append({"Factor": f, "Class": k, "Lower": lo[k] if lo is not None else c, "Upper": hi[k] if hi is not None else c, "Pixels": int(r["count"]),
                    "Flood_pixels": int(r["sum"]), "FR_rebuilt": r["FR"], "FR_original_file": O[f][k]})
pd.DataFrame(out).to_csv(FIG / "FR_toolkit_class_table.csv", index=False, float_format="%.8g", encoding="utf-8-sig")
print("\nsaved FR_toolkit_variants.csv, FR_toolkit_class_table.csv, FR_toolkit_ablation.csv in", FIG)
print("DONE. Send me the full console output and FR_toolkit_class_table.csv")
