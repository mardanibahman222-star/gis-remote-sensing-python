# -*- coding: utf-8 -*-
r"""
TEMUCO - FINAL CHECK OF THE FR MODEL (closes the two points that were only inferred)
 1. soil NaN of the TRAIN pixels filled with the most frequent class  -> must give FR = original file for ALL 15 factors
 2. exact class limits of Depression_areas (and every factor) from the TRAIN quantile edges
Outputs the max difference to Frequency_Ratio_Tables.csv, the Depression_areas limits, the AUC of the rebuilt map
(15 and 11 factors) and Figures\FR_final_check.csv. Run time about 1 minute.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
CSV = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"; ML = ROOT / "data" / "ML_Results"; FIG = ROOT / "Figures"
T, G = "Flood_3Plus_WaterFootprint", "block_id"
FE = ["Aspect","Average_precipitation","DEM","Depression_areas","Distance_major_streams","Distance_minor_streams","Distance_waterbodies",
      "Distance_roads","HAND","LULC","NDVI","Slope","Soil_hydrologic_group","Soil_type","TWI"]
F11 = [f for f in FE if f not in ("Slope","NDVI","HAND","LULC")]; CAT = {"LULC","Soil_hydrologic_group","Soil_type"}
raw = pd.read_csv(CSV); raw = raw[raw[T].isin([0,1])].copy()
for c in FE+[G]: raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=[G]); raw[FE] = raw[FE].replace([np.inf,-np.inf], np.nan); raw = raw.dropna(subset=FE, how="all").reset_index(drop=True)
y, g = raw[T].astype(int).to_numpy(), raw[G].astype(int).to_numpy()
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(raw, y, groups=g))
train = np.zeros(len(raw), bool); train[tr] = True
for c in ("Soil_hydrologic_group","Soil_type"): raw[c] = raw[c].fillna(raw.loc[train, c].mode().iloc[0])
O = {f: grp.sort_values("Factor_Class")["Frequency_Ratio"].to_numpy() for f, grp in pd.read_csv(ML/"Frequency_Ratio_Tables.csv").groupby("Factor")}
tabs, edges = {}, {}
rows = []
for f in FE:
    v = raw[f].to_numpy(float)
    if f in CAT: ids = v.astype(int); e = None
    else:
        e = np.unique(np.quantile(v[train], np.linspace(0,1,11)[1:-1])); ids = np.digitize(v, e)
    t = pd.DataFrame({"c": ids[train], "y": y[train]}).groupby("c")["y"].agg(["sum","count"])
    t["FR"] = (t["sum"]/y[train].sum())/(t["count"]/train.sum()); tabs[f], edges[f] = t, e
    ok = len(t) == len(O[f]); diff = float(np.max(np.abs(t["FR"].to_numpy()-O[f]))) if ok else float("nan")
    rows.append({"Factor": f, "Classes_rebuilt": len(t), "Classes_original": len(O[f]), "Max_abs_diff": diff})
R = pd.DataFrame(rows); print(R.to_string(index=False, float_format=lambda a: f"{a:.2e}"))
mx = R["Max_abs_diff"].max(); print("\nMAX DIFFERENCE OVER ALL 15 FACTORS: %.2e" % mx, "-> EXACT" if mx < 1e-6 else "-> NOT EXACT")
d = tabs["Depression_areas"]; e = edges["Depression_areas"]
print("\nDepression_areas edges (digitize, lower edge inclusive):", list(e)); print("class ids present:", list(d.index)); print(d.to_string())
def score(fs):
    s = np.zeros(len(raw))
    for f in fs:
        v = raw[f].to_numpy(float); ids = v.astype(int) if edges[f] is None else np.digitize(v, edges[f])
        s += pd.Series(ids).map(tabs[f]["FR"]).fillna(0).to_numpy()
    return s
S15, S11 = score(FE), score(F11)
pr = pd.read_csv(ML/"Figure9_TestSet_Predictions.csv"); assert np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te])
print("\nSpearman rebuilt vs saved FR map: %.5f" % spearmanr(S15[te], pr["Frequency Ratio"]).statistic)
a15, a11 = roc_auc_score(y[te], S15[te]), roc_auc_score(y[te], S11[te])
print("AUC 15 factors %.4f | 11 factors %.4f | drop %.4f | saved map AUC %.4f" % (a15, a11, a15-a11, roc_auc_score(y[te], pr["Frequency Ratio"])))
R.assign(AUC15=a15, AUC11=a11).to_csv(FIG/"FR_final_check.csv", index=False, encoding="utf-8-sig"); print("DONE. Send me the full console output.")
