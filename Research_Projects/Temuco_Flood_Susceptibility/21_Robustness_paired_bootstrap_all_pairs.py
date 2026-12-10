# -*- coding: utf-8 -*-
r"""
TEMUCO - PAIRED BLOCK-BOOTSTRAP FOR ALL MODEL PAIRS (incl. Frequency Ratio) + AUC PER TEST BLOCK
Uses only the saved Figure 9 test predictions (same 109,004 test pixels). Takes about 3 minutes.

Output (F:\my map\flood temuco\Figures)
  Robustness_D_paired_differences_all_pairs.csv
  Robustness_E_AUC_per_test_block.csv
"""
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(r"F:\my map\flood temuco")
PRED = ROOT / "data" / "ML_Results" / "Figure9_TestSet_Predictions.csv"
FIG = ROOT / "Figures"
MODELS = ["Random Forest", "XGBoost", "CNN", "Frequency Ratio"]
N_BOOT, SEED = 1000, 42

pr = pd.read_csv(PRED)
yt = pr["Observed_Flood"].to_numpy().astype(int)
bl = pr["block_id"].to_numpy().astype(int)
S = {m: pr[m].to_numpy(float) for m in MODELS}
ub = np.unique(bl)
idx = {b: np.flatnonzero(bl == b) for b in ub}
print("test pixels:", len(yt), "| test blocks:", len(ub))

# ---- per block AUC (how different are the blocks?)
rows = []
for b in ub:
    i = idx[b]; yy = yt[i]
    r = {"block_id": int(b), "pixels": len(i), "flood_pixels": int(yy.sum()),
         "flood_share_percent": 100 * yy.mean()}
    for m in MODELS:
        r["AUC_" + m] = roc_auc_score(yy, S[m][i]) if 0 < yy.sum() < len(yy) else np.nan
    rows.append(r)
E_ = pd.DataFrame(rows)
E_.to_csv(FIG / "Robustness_E_AUC_per_test_block.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
print("\nAUC PER TEST BLOCK")
print(E_.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("blocks with one class only (AUC undefined):", int(E_["AUC_XGBoost"].isna().sum()))

# ---- paired bootstrap, all pairs
rng = np.random.default_rng(SEED)
diff = {p: [] for p in combinations(MODELS, 2)}
for k in range(N_BOOT):
    pick = rng.choice(ub, size=len(ub), replace=True)
    ii = np.concatenate([idx[b] for b in pick]); yy = yt[ii]
    if yy.min() == yy.max():
        continue
    a = {m: roc_auc_score(yy, S[m][ii]) for m in MODELS}
    for (m1, m2) in diff:
        diff[(m1, m2)].append(a[m1] - a[m2])
out = []
for (m1, m2), d in diff.items():
    d = np.array(d); pt = roc_auc_score(yt, S[m1]) - roc_auc_score(yt, S[m2])
    lo, hi = np.percentile(d, [2.5, 97.5])
    out.append({"Pair": f"{m1} minus {m2}", "Difference": pt, "CI95_low": lo, "CI95_high": hi,
                "Interval_excludes_zero": bool(lo > 0 or hi < 0), "Bootstrap_n": len(d)})
D = pd.DataFrame(out)
D.to_csv(FIG / "Robustness_D_paired_differences_all_pairs.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
print("\nPAIRED DIFFERENCES (95 % block bootstrap)")
print(D.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nDONE. Send me the full console output.")
