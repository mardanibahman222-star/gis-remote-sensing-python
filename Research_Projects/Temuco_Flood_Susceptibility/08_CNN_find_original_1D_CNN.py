# -*- coding: utf-8 -*-
r"""
TEMUCO - FIND THE ORIGINAL 1D CNN (the one that made the saved CNN map and the AUC 0.8964)
Your old toolkit (04_train_evaluate.py) shows the exact CNN: StandardScaler -> Conv1d(1,32,3,pad1)-ReLU-MaxPool(2)
-> Conv1d(32,64,3,pad1)-ReLU-MaxPool(2) -> Flatten -> Linear(128)-ReLU-Linear(1); BCEWithLogits(pos_weight = neg/pos);
Adam 1e-3; batch 2048; torch.manual_seed(42); torch.randperm each epoch; default CNN_EPOCHS = 15.
Unknown for Temuco: the number of epochs and how the missing soil values were filled.
This script trains with that exact code, takes snapshots at several epoch numbers (a snapshot is identical to a separate
run with that many epochs) for 2 soil fills (most frequent class / median), and compares each with the SAVED CNN
predictions of the test set (Figure9_TestSet_Predictions.csv): Spearman and AUC. If one snapshot gives Spearman > 0.999 and
the same AUC (0.8964), it is the original CNN. Then the ablation (15 vs 11 factors) is run with exactly that setting, 3 seeds.
Run time: about 40-90 minutes on CPU (progress is printed). Needs torch (already installed on your PC).
Outputs  Figures\CNN_original_search.csv, CNN_original_ablation.csv
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore"); torch.set_num_threads(max(1, torch.get_num_threads()))
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
CSV = ROOT / "data" / "csv_output" / "Temuco_Flood_15Factors.csv"; ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"; FIG.mkdir(parents=True, exist_ok=True)
TARGET, GROUP = "Flood_3Plus_WaterFootprint", "block_id"
FEATURES = ["Aspect", "Average_precipitation", "DEM", "Depression_areas", "Distance_major_streams", "Distance_minor_streams",
            "Distance_waterbodies", "Distance_roads", "HAND", "LULC", "NDVI", "Slope", "Soil_hydrologic_group", "Soil_type", "TWI"]
F11 = [f for f in FEATURES if f not in ("Slope", "NDVI", "HAND", "LULC")]
CHECK = [2, 3, 5, 8, 10, 12, 15, 20, 25, 30]
def banner(t): print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78, flush=True)

raw = pd.read_csv(CSV); raw = raw[raw[TARGET].isin([0, 1])].copy()
for c in FEATURES + [GROUP]: raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw = raw.dropna(subset=[GROUP]); raw[FEATURES] = raw[FEATURES].replace([np.inf, -np.inf], np.nan)
raw = raw.dropna(subset=FEATURES, how="all").reset_index(drop=True)
y, g = raw[TARGET].astype(int).to_numpy(), raw[GROUP].astype(int).to_numpy()
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(raw, y, groups=g))
pr = pd.read_csv(ML / "Figure9_TestSet_Predictions.csv")
assert len(pr) == len(te) and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te])
ccol = [c for c in pr.columns if "cnn" in c.lower()]; print("columns of the saved file:", list(pr.columns)); print("CNN column used:", ccol)
real = pr[ccol[0]].to_numpy(float)
print("saved CNN AUC on the test set: %.4f (paper 0.8964)" % roc_auc_score(y[te], real), flush=True)

def make_X(fill, feats):
    X = raw[feats].copy()
    for c in ("Soil_type", "Soil_hydrologic_group"):
        if c in feats:
            X.loc[X[c] == -9999, c] = np.nan
            X[c] = X[c].fillna(X.iloc[tr][c].mode().iloc[0] if fill == "mode" else X.iloc[tr][c].median())
    for c in X.columns: X[c] = X[c].fillna(X.iloc[tr][c].median())
    return X.to_numpy(float)

def run(X, seed, checks):
    Xtr, Xte, ytr = X[tr], X[te], y[tr]
    torch.manual_seed(seed)
    sc = StandardScaler().fit(Xtr)
    A = torch.tensor(sc.transform(Xtr), dtype=torch.float32).unsqueeze(1); B = torch.tensor(sc.transform(Xte), dtype=torch.float32).unsqueeze(1)
    t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    body = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                         nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten())
    flat = body(torch.zeros(1, 1, A.shape[2])).shape[1]
    net = nn.Sequential(body, nn.Linear(flat, 128), nn.ReLU(), nn.Linear(128, 1))
    pw = torch.tensor([(len(ytr) - ytr.sum()) / max(1, ytr.sum())], dtype=torch.float32)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw); opt = torch.optim.Adam(net.parameters(), lr=1e-3); n, bs = len(A), 2048
    out = {}; t0 = time.time()
    for ep in range(1, max(checks) + 1):
        perm = torch.randperm(n); net.train()
        for i in range(0, n, bs):
            b = perm[i:i + bs]; opt.zero_grad(); lf(net(A[b]), t[b]).backward(); opt.step()
        if ep in checks:
            net.eval()
            with torch.no_grad(): out[ep] = torch.sigmoid(net(B)).squeeze(1).numpy()
            print(f"    epoch {ep:3d} done ({time.time()-t0:.0f}s)", flush=True)
    return out

banner("SEARCH: exact CNN code, epochs x soil fill, compared with the SAVED CNN predictions")
rows = []; best = None
for fill in ("mode", "median"):
    X = make_X(fill, FEATURES); print(f"soil fill = {fill}", flush=True)
    outs = run(X, 42, CHECK)
    for ep, p in outs.items():
        rho = spearmanr(p, real).statistic; auc = roc_auc_score(y[te], p)
        rows.append({"Soil_fill": fill, "Epochs": ep, "Spearman_vs_saved": rho, "AUC": auc, "AUC_saved": roc_auc_score(y[te], real)})
        print(f"  fill={fill:6s} epochs={ep:3d}  Spearman vs saved CNN = {rho:.5f}   AUC = {auc:.4f}", flush=True)
        if best is None or rho > best[0]: best = (rho, fill, ep, auc)
R = pd.DataFrame(rows); R.to_csv(FIG / "CNN_original_search.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
rho, fill, ep, auc = best
print("\nBEST: soil fill=%s, epochs=%d, Spearman=%.5f, AUC=%.4f (saved %.4f)" % (fill, ep, rho, auc, roc_auc_score(y[te], real)))
print("ORIGINAL CNN REPRODUCED" if rho > 0.999 else "NOT an exact match (Spearman < 0.999): the saved map came from another training run; the numbers below are for the SAME architecture, not the same weights")

banner("ABLATION with the best setting (epochs=%d, fill=%s), 3 seeds" % (ep, fill))
ab = []
for nm, fs in (("15 factors", FEATURES), ("11 factors (no Slope, NDVI, HAND, LULC)", F11)):
    X = make_X(fill, fs)
    for s in (42, 1, 2):
        p = run(X, s, [ep])[ep]; a = roc_auc_score(y[te], p); ab.append({"Factors": nm, "Seed": s, "Epochs": ep, "Test_AUC": a})
        print(f"  {nm:42s} seed {s:2d} AUC = {a:.4f}", flush=True)
A = pd.DataFrame(ab); A.to_csv(FIG / "CNN_original_ablation.csv", index=False, float_format="%.5f", encoding="utf-8-sig")
print(A.groupby("Factors")["Test_AUC"].agg(["mean", "std"]).to_string(float_format=lambda v: f"{v:.4f}"))
print("\nDONE. Send me the full console output.")
