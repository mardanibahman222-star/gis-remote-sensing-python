# -*- coding: utf-8 -*-
r"""
TEMUCO - FIGURE: SENAPRED CRITICAL POINTS PER SUSCEPTIBILITY CLASS, FOUR MODELS
(equivalent of the base-paper bar chart "Flood Sensors vs susceptibility class")

For every model map (RF, CNN, Frequency Ratio, XGBoost) the susceptibility value is read
at each SENAPRED high / very-high risk point, the value is placed in one of five classes
(0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0, same limits as script 06 and 09), and the
percentage of points per class is drawn as grouped bars.

Inputs
  F:\my map\flood temuco\data\ML_Results\Temuco_Flood_Susceptibility_{RF,CNN,FR,XGBoost}.tif
  F:\my map\flood temuco\Figures\SENAPRED_Temuco_High_Flood_Candidates_2026.csv
      columns: Nivel_de_R (Alto / Muy Alto), Longitud, Latitud

Outputs  (F:\my map\flood temuco\Figures)
  Figure_SENAPRED_Points_By_Class_Four_Models.png / .pdf
  SENAPRED_Points_By_Class_Four_Models.csv       (counts and percentages)
  SENAPRED_Points_Model_Values.csv               (susceptibility value of every point, every model)

Optional: python script.py "D:\other\root"   to use another project folder.
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
ML = ROOT / "data" / "ML_Results"
FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

POINTS_CSV = FIG / "SENAPRED_Temuco_High_Flood_Candidates_2026.csv"

# plotting order and hatch patterns (black and white, as in the base paper)
MODELS = [
    ("Random Forest", "Temuco_Flood_Susceptibility_RF.tif", "\\\\\\"),
    ("CNN", "Temuco_Flood_Susceptibility_CNN.tif", "xxx"),
    ("Frequency Ratio", "Temuco_Flood_Susceptibility_FR.tif", "..."),
    ("XGBoost", "Temuco_Flood_Susceptibility_XGBoost.tif", "///"),
]
CLASS_NAMES = ["Very Low", "Low", "Moderate", "High", "Very High"]
LIMITS = [0, 0.2, 0.4, 0.6, 0.8]          # lower bound of each class

print("=" * 76)
print("TEMUCO - SENAPRED POINTS PER SUSCEPTIBILITY CLASS (FOUR MODELS)")
print("=" * 76)

for p in [POINTS_CSV] + [ML / f for _, f, _ in MODELS]:
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")

# ---------------------------------------------------------------- points -----
pts = pd.read_csv(POINTS_CSV, encoding="utf-8-sig")
for c in ("Nivel_de_R", "Longitud", "Latitud"):
    if c not in pts.columns:
        raise ValueError(f"Column missing in the SENAPRED csv: {c}")
pts["Nivel_de_R"] = pts["Nivel_de_R"].astype(str).str.strip()
pts["Longitud"] = pd.to_numeric(pts["Longitud"], errors="coerce")
pts["Latitud"] = pd.to_numeric(pts["Latitud"], errors="coerce")
pts = pts[pts["Nivel_de_R"].isin(["Alto", "Muy Alto"])].dropna(
    subset=["Longitud", "Latitud"]).reset_index(drop=True)
print("SENAPRED high / very-high risk points:", len(pts))
print(pts["Nivel_de_R"].value_counts().to_string())
if len(pts) == 0:
    raise SystemExit("No SENAPRED points found.")

def to_class(v):
    if not np.isfinite(v):
        return "NoData"
    k = np.searchsorted(LIMITS, v, side="right") - 1
    return CLASS_NAMES[int(np.clip(k, 0, 4))]

# ---------------------------------------------------------- sample rasters ---
values = pts[["Longitud", "Latitud"]].copy()
for name, fname, _ in MODELS:
    with rasterio.open(ML / fname) as src:
        arr_min_max = None
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = tr.transform(pts["Longitud"].to_numpy(), pts["Latitud"].to_numpy())
        v = np.full(len(pts), np.nan)
        for i, (xx, yy) in enumerate(zip(x, y)):
            if not (src.bounds.left <= xx <= src.bounds.right and
                    src.bounds.bottom <= yy <= src.bounds.top):
                continue
            s = float(next(src.sample([(xx, yy)]))[0])
            if np.isfinite(s) and (src.nodata is None or s != src.nodata):
                v[i] = s
        # range check on the whole raster (values must be 0-1 for the class limits)
        band = src.read(1, masked=True)
        lo, hi = float(band.min()), float(band.max())
        print(f"{name:16s} raster range {lo:.4f} to {hi:.4f} | "
              f"valid points {int(np.isfinite(v).sum())}/{len(v)}")
        if lo < -0.001 or hi > 1.001:
            raise ValueError(f"{name}: values are not in 0-1; rescale before classifying.")
    values[name] = v

# only points valid in ALL four maps, so every model is judged on the same points
valid = np.all(np.isfinite(values[[m[0] for m in MODELS]].to_numpy()), axis=1)
print(f"\nPoints valid in all four maps: {int(valid.sum())} of {len(pts)}")
if valid.sum() == 0:
    raise SystemExit("No point is valid in all four maps.")
values["Risk_level"] = pts["Nivel_de_R"]
values.to_csv(FIG / "SENAPRED_Points_Model_Values.csv", index=False,
              float_format="%.6f", encoding="utf-8-sig")
vv = values[valid]

# ----------------------------------------------------------------- counts ----
rows, pct = [], {}
for name, _, _ in MODELS:
    cls = vv[name].apply(to_class)
    counts = cls.value_counts().reindex(CLASS_NAMES, fill_value=0)
    pct[name] = counts / counts.sum() * 100
    for c in CLASS_NAMES:
        rows.append({"Model": name, "Class": c, "Points": int(counts[c]),
                     "Percent": float(pct[name][c])})
table = pd.DataFrame(rows)
table.to_csv(FIG / "SENAPRED_Points_By_Class_Four_Models.csv", index=False,
             float_format="%.3f", encoding="utf-8-sig")

print("\nNUMBER OF SENAPRED POINTS PER CLASS")
print(table.pivot(index="Class", columns="Model", values="Points")
      .reindex(CLASS_NAMES)[[m[0] for m in MODELS]].to_string())
print("\nHIGH + VERY HIGH CLASSES")
for name, _, _ in MODELS:
    n_hh = int(table[(table.Model == name) & table.Class.isin(["High", "Very High"])].Points.sum())
    print(f"{name:16s} {n_hh}/{int(valid.sum())} points = {n_hh / valid.sum() * 100:.1f} %")

# ----------------------------------------------------------------- figure ----
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
fig, ax = plt.subplots(figsize=(13, 4.6))
nb = len(MODELS)
width = 0.19
xs = np.arange(len(CLASS_NAMES))
for i, (name, _, hatch) in enumerate(MODELS):
    ax.bar(xs + (i - (nb - 1) / 2) * width, [pct[name][c] for c in CLASS_NAMES],
           width=width, facecolor="white", edgecolor="black", hatch=hatch,
           linewidth=0.9, label=name)
ax.set_xticks(xs)
ax.set_xticklabels([f"{c}\nSusceptibility" for c in CLASS_NAMES], fontsize=12)
ax.set_xlabel("Susceptibility", fontsize=13, fontweight="bold")
ax.set_ylabel("SENAPRED critical points (%)", fontsize=13, fontweight="bold")
ax.set_ylim(0, max(max(p.max() for p in pct.values()) * 1.25, 10))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper center", ncol=nb, frameon=False, fontsize=12,
          bbox_to_anchor=(0.5, 1.02))
ax.text(0.995, 0.97, f"n = {int(valid.sum())} points", transform=ax.transAxes,
        ha="right", va="top", fontsize=10)
plt.tight_layout()
fig.savefig(FIG / "Figure_SENAPRED_Points_By_Class_Four_Models.png", dpi=600, bbox_inches="tight")
fig.savefig(FIG / "Figure_SENAPRED_Points_By_Class_Four_Models.pdf", bbox_inches="tight")
plt.close(fig)

print("\nSaved in", FIG)
print(" - Figure_SENAPRED_Points_By_Class_Four_Models.png / .pdf")
print(" - SENAPRED_Points_By_Class_Four_Models.csv")
print(" - SENAPRED_Points_Model_Values.csv")
print("\nNOTE: SENAPRED points are declared critical points, not observed floods.")
print("DONE.")
