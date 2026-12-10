# -*- coding: utf-8 -*-
r"""
TEMUCO - CNN: COMPLETE SEARCH FOR THE ORIGINAL SETTING + ABLATION WITH THE BEST SETTING (one script, nothing else to run)
Known: script 34 -> our CNN runs agree with each other at Spearman 0.96 but only 0.92 with the saved CNN map, saved AUC 0.8964 is above all our runs.
So the saved map came from another setting. This script tests, against the SAVED map (Figure9_TestSet_Predictions.csv, column CNN):
  STAGE 1  one training per variant, snapshots at 10/15/20 epochs:
           base | reversed feature order | 4 random feature orders | no pos_weight | head 64 + dropout 0.3 | MinMax scaler |
           batch 512 | learning rate 3e-4
  STAGE 2  the variant with the highest Spearman is combined with its best epoch; verdict:
           >= 0.99  ORIGINAL SETTING FOUND  |  0.95-0.99  same family, not identical  |  < 0.95  NOT FOUND
  STAGE 3  ablation (15 factors vs 11 factors without Slope, NDVI, HAND, LULC) with the best setting, seeds 42, 1, 2
Everything is printed; nothing is hidden. Run time about 1.5 hours on CPU (progress lines are printed).
Outputs  Figures\CNN_full_search.csv, CNN_full_ablation.csv
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, MinMaxScaler
warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
CSV = ROOT/"data"/"csv_output"/"Temuco_Flood_15Factors.csv"; ML = ROOT/"data"/"ML_Results"; FIG = ROOT/"Figures"; FIG.mkdir(parents=True, exist_ok=True)
T, G = "Flood_3Plus_WaterFootprint", "block_id"
FE = ["Aspect","Average_precipitation","DEM","Depression_areas","Distance_major_streams","Distance_minor_streams","Distance_waterbodies",
      "Distance_roads","HAND","LULC","NDVI","Slope","Soil_hydrologic_group","Soil_type","TWI"]
DROP = ("Slope","NDVI","HAND","LULC")
def banner(t): print("\n"+"="*78+"\n"+t+"\n"+"="*78, flush=True)
raw = pd.read_csv(CSV); raw = raw[raw[T].isin([0,1])].copy()
for c in FE+[G]: raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=[G]); raw[FE] = raw[FE].replace([np.inf,-np.inf], np.nan); raw = raw.dropna(subset=FE, how="all").reset_index(drop=True)
y, g = raw[T].astype(int).to_numpy(), raw[G].astype(int).to_numpy()
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(raw, y, groups=g))
pr = pd.read_csv(ML/"Figure9_TestSet_Predictions.csv"); assert np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te]); real = pr["CNN"].to_numpy(float)
auc_saved = roc_auc_score(y[te], real); print("saved CNN AUC %.4f | train rows %d | test rows %d" % (auc_saved, len(tr), len(te)), flush=True)
X0 = raw[FE].copy()
for c in ("Soil_type","Soil_hydrologic_group"): X0[c] = X0[c].fillna(X0.iloc[tr][c].mode().iloc[0])
for c in X0.columns: X0[c] = X0[c].fillna(X0.iloc[tr][c].median())
X0 = X0.to_numpy(float)

def run(cols, snaps, seed=42, pos_weight=True, head="128", scaler="std", batch=2048, lr=1e-3):
    X = X0[:, cols]; torch.manual_seed(seed); sc = (StandardScaler() if scaler == "std" else MinMaxScaler()).fit(X[tr])
    A = torch.tensor(sc.transform(X[tr]), dtype=torch.float32).unsqueeze(1); B = torch.tensor(sc.transform(X[te]), dtype=torch.float32).unsqueeze(1)
    t = torch.tensor(y[tr], dtype=torch.float32).unsqueeze(1)
    body = nn.Sequential(nn.Conv1d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten())
    flat = body(torch.zeros(1,1,A.shape[2])).shape[1]
    tail = [nn.Linear(flat,128), nn.ReLU(), nn.Linear(128,1)] if head == "128" else [nn.Linear(flat,64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64,1)]
    net = nn.Sequential(body, *tail)
    pw = torch.tensor([(len(tr)-y[tr].sum())/max(1,y[tr].sum())], dtype=torch.float32) if pos_weight else None
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); opt = torch.optim.Adam(net.parameters(), lr=lr); out = {}
    for ep in range(1, max(snaps)+1):
        perm = torch.randperm(len(A)); net.train()
        for i in range(0, len(A), batch):
            b = perm[i:i+batch]; opt.zero_grad(); lf(net(A[b]), t[b]).backward(); opt.step()
        if ep in snaps:
            net.eval()
            with torch.no_grad(): out[ep] = torch.sigmoid(net(B)).squeeze(1).numpy()
    return out

idx = list(range(15)); rng = np.random.RandomState(0)
VARS = [("base", dict(cols=idx)), ("reversed order", dict(cols=idx[::-1]))] + \
       [(f"random order {k}", dict(cols=[int(i) for i in rng.permutation(15)])) for k in (1,2,3,4)] + \
       [("no pos_weight", dict(cols=idx, pos_weight=False)), ("head 64 + dropout 0.3", dict(cols=idx, head="64d")),
        ("MinMax scaler", dict(cols=idx, scaler="mm")), ("batch 512", dict(cols=idx, batch=512)), ("lr 3e-4", dict(cols=idx, lr=3e-4))]
SN = [10,15,20]
banner("STAGE 1  variants vs the SAVED map (Spearman | AUC) at 10 / 15 / 20 epochs")
rows = []; best = None
for nm, kw in VARS:
    t0 = time.time(); outs = run(snaps=SN, **kw)
    for ep, p in outs.items():
        rho = spearmanr(p, real).statistic; auc = roc_auc_score(y[te], p)
        rows.append({"Variant": nm, "Epochs": ep, "Spearman_vs_saved": rho, "AUC": auc, "Columns": " ".join(map(str, kw["cols"]))})
        if best is None or rho > best[0]: best = (rho, nm, ep, auc, kw)
    r = [x for x in rows if x["Variant"] == nm]
    print("%-24s " % nm + " | ".join("ep%d: %.4f / %.4f" % (x["Epochs"], x["Spearman_vs_saved"], x["AUC"]) for x in r) + "   (%.0fs)" % (time.time()-t0), flush=True)
pd.DataFrame(rows).to_csv(FIG/"CNN_full_search.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
rho, nm, ep, auc, kw = best
banner("STAGE 2  verdict")
print("BEST: %s, %d epochs, Spearman %.4f, AUC %.4f (saved %.4f)" % (nm, ep, rho, auc, auc_saved))
verdict = "ORIGINAL SETTING FOUND" if rho >= 0.99 else ("SAME FAMILY, NOT IDENTICAL" if rho >= 0.95 else "NOT FOUND (best Spearman below 0.95; our own runs agree at 0.96)")
print("VERDICT:", verdict, flush=True)
banner("STAGE 3  ablation with the best setting (%s, %d epochs), seeds 42, 1, 2" % (nm, ep))
order = kw["cols"]; o11 = [i for i in order if FE[i] not in DROP]; extra = {k: v for k, v in kw.items() if k != "cols"}; ab = []
for lab, cols in (("15 factors", order), ("11 factors (no Slope, NDVI, HAND, LULC)", o11)):
    for s in (42,1,2):
        p = run(cols, [ep], seed=s, **extra)[ep]; a = roc_auc_score(y[te], p); ab.append({"Factors": lab, "Seed": s, "Test_AUC": a})
        print("  %-42s seed %2d  AUC = %.4f" % (lab, s, a), flush=True)
A = pd.DataFrame(ab); A.to_csv(FIG/"CNN_full_ablation.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
S = A.groupby("Factors")["Test_AUC"].agg(["mean","std"]); print(S.to_string(float_format=lambda v: f"{v:.4f}"))
print("drop = %.4f" % (S.loc["15 factors","mean"]-S.loc["11 factors (no Slope, NDVI, HAND, LULC)","mean"]))
print("\nDONE. Send me the full console output.")
