# -*- coding: utf-8 -*-
r"""
TEMUCO - FR AND CNN: REBUILD, REPRODUCTION CHECK AND ABLATION (nothing is typed in by hand)

WHY THIS SCRIPT EXISTS
  The code that made Temuco_Flood_Susceptibility_FR.tif and _CNN.tif was not found. So the two models are
  rebuilt here from the method text of the paper and from your Table 4 script, and they are CHECKED against
  the saved test predictions of Figure 9 (Figure9_TestSet_Predictions.csv, the real FR and CNN maps sampled
  at the 109,004 test pixels). Only a rebuilt model that reproduces the real one may be reported.

PART 1  FREQUENCY RATIO (FR)  -  classes exactly as in your Table 4 script (article thresholds if at least two
        populated classes, otherwise five quantile classes; Aspect = flat + 8 directions; LULC and soil classes
        = original codes). Score of a pixel = sum of the FR values of its 15 classes.
        Version A  "as in the paper"  : FR table built from ALL valid pixels (flood and non-flood), then the AUC is
                   computed on the test blocks. The test blocks therefore also helped to build the table.
        Version B  "train blocks only": FR table built from the training blocks only (honest test).
        Both versions are run with 15 factors and with 11 factors (without Slope, NDVI, HAND, LULC = the four
        factors used in the label rule).
PART 2  CNN (PyTorch)  -  1-D convolutional network on the 15 (or 11) factors of every pixel:
        Conv1d(32)-ReLU-MaxPool - Conv1d(64)-ReLU-MaxPool - Dense(64)-Dropout - Dense(1)+sigmoid,
        Adam, binary cross-entropy, StandardScaler, early stopping on a validation part of the TRAIN blocks.
        15 vs 11 factors, several seeds. The architecture of the original CNN is unknown, so the reproduction
        check below decides whether this CNN may be reported as "re-implemented CNN".
CHECKS PRINTED
  * pixel counts of the FR mask against the paper numbers (518,834 pixels, 190,729 flood pixels)
  * the saved Figure-9 predictions are in the same row order as the split of this script
  * FR   : AUC of the rebuilt FR (version A) vs AUC of the real FR map (0.8030) and the Spearman correlation
  * CNN  : AUC of the rebuilt CNN vs AUC of the real CNN map (0.8964) and the Spearman correlation

Inputs   F:\my map\flood temuco\data\csv_output\Temuco_Flood_15Factors.csv
         F:\my map\flood temuco\data\ML_Results\Figure9_TestSet_Predictions.csv
Outputs  F:\my map\flood temuco\Figures\Robustness_F_FR_CNN_ablation.csv   (+ Robustness_F_FR_class_tables.csv)
Install  pip install torch   (only for PART 2; if torch is missing PART 1 still runs)
Run time PART 1 about 1 min, PART 2 about 5-20 min (CPU).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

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
LABEL_RULE_FACTORS = ["Slope", "NDVI", "HAND", "LULC"]
FEATURES_11 = [f for f in FEATURES if f not in LABEL_RULE_FACTORS]
CATEGORICAL = {"LULC", "Soil_hydrologic_group", "Soil_type"}
ARTICLE_BINS = {                       # copied from your Table 4 script
    "DEM": [0.55, 1.42, 3.52, 7.12],
    "Slope": [0.1, 1.6],
    "Distance_roads": [120, 414, 921, 2247],
    "Distance_major_streams": [100, 150, 200, 250],
    "Distance_minor_streams": [25, 50, 75, 100],
    "TWI": [4, 5.1, 7.5, 10.7],
    "NDVI": [-0.135, 0.21, 0.40, 0.53],
    "Average_precipitation": [1554, 1602, 1636, 1695],
    "Depression_areas": [0],
}
PAPER_FR_AUC, PAPER_CNN_AUC = 0.8030, 0.8964          # Table 6 / Figure 9 of the paper
PAPER_MASK_PIXELS, PAPER_MASK_FLOOD = 518834, 190729
RUN_CNN = True
CNN_SEEDS = [1, 2, 3]
MAX_EPOCHS, PATIENCE, BATCH, LR = 30, 5, 2048, 1e-3


def banner(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)


# ------------------------------------------------------------------ data (same cleaning as scripts 03 and 16)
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
y = df[TARGET].to_numpy()
g = df[GROUP].to_numpy()
print("records:", len(df), "| blocks:", len(np.unique(g)), "| flood share: %.1f %%" % (y.mean() * 100))

tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(df, y, groups=g))
print("paper split -> train", len(tr_idx), "| test", len(te_idx), "| test blocks", len(np.unique(g[te_idx])))
is_test = np.zeros(len(df), bool)
is_test[te_idx] = True

# soil sentinel -9999 is "no data" in your Table 4 script
X = df[FEATURES].copy()
for c in ("Soil_type", "Soil_hydrologic_group"):
    X.loc[X[c] == -9999, c] = np.nan

# ------------------------------------------------------------------ saved real predictions (alignment check)
pr = None
if PRED_CSV.exists():
    pr = pd.read_csv(PRED_CSV)
    ok = (len(pr) == len(te_idx)
          and np.array_equal(pr["Observed_Flood"].to_numpy().astype(int), y[te_idx])
          and np.array_equal(pr[GROUP].to_numpy().astype(int), g[te_idx]))
    print("\nFigure-9 predictions are in the same row order as this split:", ok)
    if not ok:
        print("WARNING: row order differs, the Spearman checks against the real maps are skipped.")
        pr = None
else:
    print("\nWARNING: Figure9_TestSet_Predictions.csv not found, the checks against the real maps are skipped.")

# ------------------------------------------------------------------ PART 1 : FR
banner("PART 1 - FREQUENCY RATIO")
mask = X.notna().all(axis=1).to_numpy()
print("pixels with all 15 factors valid : %d   (paper: %d)" % (mask.sum(), PAPER_MASK_PIXELS))
print("flood pixels in that mask        : %d   (paper: %d)" % (y[mask].sum(), PAPER_MASK_FLOOD))
if mask.sum() != PAPER_MASK_PIXELS or y[mask].sum() != PAPER_MASK_FLOOD:
    print("NOTE: the counts differ from the paper. Do not report FR numbers until this is understood.")


def classify(name, v):
    """class id of every value (same rules as your Table 4 script); v must be finite"""
    v = np.asarray(v, float)
    if name == "Aspect":
        cid = np.zeros(len(v), int)
        d = v >= 0
        cid[d] = (np.floor((np.mod(v[d], 360) + 22.5) / 45).astype(int) % 8) + 1
        return cid, "flat + 8 directions", []
    if name in CATEGORICAL:
        return v.astype(int), "original codes", []
    if name in ARTICLE_BINS:
        edges = ARTICLE_BINS[name]
        cid = np.digitize(v, edges, right=False)
        _, counts = np.unique(cid, return_counts=True)
        if np.sum(counts >= max(1, int(len(v) * 0.001))) >= 2:
            return cid, "article thresholds", edges
    edges = np.unique(np.quantile(v, np.linspace(0, 1, 6)[1:-1])).tolist()
    return np.digitize(v, edges, right=False), "five quantile classes", edges


def class_ids_for_all(name, col_valid_values):
    """edges are fixed on ALL valid pixels (no label is used), then applied to every valid pixel"""
    cid, how, edges = classify(name, col_valid_values)
    return cid, how, edges


cls = {}          # factor -> class id array for the pixels of the mask (aligned with idx_mask)
how_cls = {}
idx_mask = np.flatnonzero(mask)
for f in FEATURES:
    cid, how, edges = class_ids_for_all(f, X[f].to_numpy()[idx_mask])
    cls[f] = cid
    how_cls[f] = (how, edges)
    print(f"  {f:24s} {how:22s} classes: {len(np.unique(cid))}")
y_m = y[idx_mask]
test_m = is_test[idx_mask]


def fr_tables(train_sel, factors):
    """FR per class, built from the pixels selected by train_sel (boolean over the mask pixels)"""
    nf, n = y_m[train_sel].sum(), train_sel.sum()
    tabs = {}
    for f in factors:
        c = cls[f][train_sel]
        s = pd.DataFrame({"c": c, "y": y_m[train_sel]}).groupby("c")["y"].agg(["sum", "count"])
        fr = (s["sum"] / nf) / (s["count"] / n)
        tabs[f] = fr.to_dict()
    return tabs


def fr_score(tabs, factors):
    sc = np.zeros(len(y_m))
    for f in factors:
        sc += pd.Series(cls[f]).map(tabs[f]).fillna(1.0).to_numpy()     # unseen class -> neutral FR = 1
    return sc


rows = []
class_rows = []
fr_scores = {}
for ver, label in (("A", "FR as in the paper (table from all valid pixels)"),
                   ("B", "FR honest (table from train blocks only)")):
    for fs_name, fs in (("15 factors", FEATURES), ("11 factors", FEATURES_11)):
        sel = np.ones(len(y_m), bool) if ver == "A" else ~test_m
        tabs = fr_tables(sel, fs)
        sc = fr_score(tabs, fs)
        auc = roc_auc_score(y_m[test_m], sc[test_m])
        fr_scores[(ver, fs_name)] = sc
        rows.append({"Model": "FR", "Variant": ver, "Factors": fs_name, "Seed": "", "Test_AUC": auc,
                     "Test_pixels": int(test_m.sum())})
        print(f"  FR version {ver}  {fs_name:11s} test AUC = {auc:.4f}   (test pixels {int(test_m.sum())})")
        if fs_name == "15 factors":
            for f in fs:
                for c, v in tabs[f].items():
                    class_rows.append({"Version": ver, "Factor": f, "Class": c, "FR": v})
pd.DataFrame(class_rows).to_csv(FIG / "Robustness_F_FR_class_tables.csv", index=False,
                                float_format="%.5f", encoding="utf-8-sig")

banner("REPRODUCTION CHECK OF FR")
aucA = rows[0]["Test_AUC"]
print(f"rebuilt FR (version A, 15 factors) test AUC : {aucA:.4f}")
print(f"real FR map (paper)                          : {PAPER_FR_AUC:.4f}")
if pr is not None:
    te_pos = {int(i): k for k, i in enumerate(te_idx)}
    sub = np.array([te_pos[int(i)] for i in idx_mask[test_m]])
    real_fr = pr["Frequency Ratio"].to_numpy(float)[sub]
    myA = fr_scores[("A", "15 factors")][test_m]
    ok = np.isfinite(real_fr)
    rho = spearmanr(myA[ok], real_fr[ok]).statistic
    print(f"AUC of the saved real FR map on the same pixels : {roc_auc_score(y_m[test_m][ok], real_fr[ok]):.4f}")
    print(f"Spearman correlation rebuilt FR vs real FR map  : {rho:.4f}")
    print("Rule: the rebuilt FR may be used for the ablation only if the AUC difference is below about 0.005 and "
          "the Spearman correlation is above about 0.98.")

# ------------------------------------------------------------------ PART 2 : CNN
if RUN_CNN:
    banner("PART 2 - CNN (PyTorch)")
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:
        print("torch is not installed:", exc)
        print("Install it with:  pip install torch   and run this script again (PART 1 is already saved below).")
        RUN_CNN = False

if RUN_CNN:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    Xall = X.copy()

    class Net(nn.Module):
        def __init__(self, n_feat):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
            with torch.no_grad():
                n_flat = self.conv(torch.zeros(1, 1, n_feat)).numel()
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

        def forward(self, x):
            return self.head(self.conv(x)).squeeze(1)          # logits; sigmoid is inside the loss / predict

    def predict(model, A):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(A), 8192):
                xb = torch.tensor(A[i:i + 8192, None, :], dtype=torch.float32, device=dev)
                out.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(out)

    def run_cnn(fs, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        a, v = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(tr_idx, groups=g[tr_idx]))
        fit_idx, val_idx = tr_idx[a], tr_idx[v]
        med = Xall.iloc[fit_idx][fs].median()
        prep = lambda ix: Xall.iloc[ix][fs].fillna(med).to_numpy(float)
        sc = StandardScaler().fit(prep(fit_idx))
        Xf, Xv, Xt = sc.transform(prep(fit_idx)), sc.transform(prep(val_idx)), sc.transform(prep(te_idx))
        yf, yv = y[fit_idx], y[val_idx]
        model = Net(len(fs)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        lossf = nn.BCEWithLogitsLoss()
        Xf_t = torch.tensor(Xf[:, None, :], dtype=torch.float32, device=dev)
        yf_t = torch.tensor(yf, dtype=torch.float32, device=dev)
        best, best_state, bad = -1, None, 0
        for ep in range(MAX_EPOCHS):
            model.train()
            perm = torch.randperm(len(Xf_t), device=dev)
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]
                opt.zero_grad()
                loss = lossf(model(Xf_t[b]), yf_t[b])
                loss.backward()
                opt.step()
            vauc = roc_auc_score(yv, predict(model, Xv))
            if vauc > best + 1e-4:
                best, bad = vauc, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(best_state)
        pt = predict(model, Xt)
        return roc_auc_score(y[te_idx], pt), best, ep + 1, pt

    cnn_pred_15 = None
    for fs_name, fs in (("15 factors", FEATURES), ("11 factors", FEATURES_11)):
        for seed in CNN_SEEDS:
            t0 = time.time()
            auc, vauc, nep, pt = run_cnn(fs, seed)
            if fs_name == "15 factors" and cnn_pred_15 is None:
                cnn_pred_15 = pt
            rows.append({"Model": "CNN", "Variant": "re-implemented", "Factors": fs_name, "Seed": seed,
                         "Test_AUC": auc, "Test_pixels": len(te_idx)})
            print(f"  CNN {fs_name:11s} seed {seed}: test AUC = {auc:.4f} (validation {vauc:.4f}, "
                  f"{nep} epochs, {time.time() - t0:.0f} s)")

    banner("REPRODUCTION CHECK OF CNN")
    c15 = [r["Test_AUC"] for r in rows if r["Model"] == "CNN" and r["Factors"] == "15 factors"]
    print(f"rebuilt CNN, 15 factors, mean test AUC : {np.mean(c15):.4f}  (sd {np.std(c15, ddof=1) if len(c15) > 1 else 0:.4f})")
    print(f"real CNN map (paper)                    : {PAPER_CNN_AUC:.4f}")
    if pr is not None and cnn_pred_15 is not None:
        real_cnn = pr["CNN"].to_numpy(float)
        ok = np.isfinite(real_cnn)
        print(f"Spearman correlation rebuilt CNN vs real CNN map : {spearmanr(cnn_pred_15[ok], real_cnn[ok]).statistic:.4f}")
    print("Rule: report the CNN ablation only if the AUC of the rebuilt CNN is within about 0.01 of 0.8964. "
          "If not, say in the paper that the CNN could not be reproduced and give no CNN ablation.")

# ------------------------------------------------------------------ summary
banner("SUMMARY")
R = pd.DataFrame(rows)
R.to_csv(FIG / "Robustness_F_FR_CNN_ablation.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
S = R.groupby(["Model", "Variant", "Factors"])["Test_AUC"].agg(["mean", "std", "count"]).reset_index()
print(S.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
for (m, v), d in R.groupby(["Model", "Variant"]):
    a = d[d.Factors == "15 factors"]["Test_AUC"].mean()
    b = d[d.Factors == "11 factors"]["Test_AUC"].mean()
    print(f"{m:4s} {v:15s} drop when the 4 label-rule factors are removed: {a - b:+.4f}  ({a:.4f} -> {b:.4f})")
print("\nSaved:", FIG / "Robustness_F_FR_CNN_ablation.csv")
print("\nDONE. Send me the full console output. I will write the text only from these numbers.")
