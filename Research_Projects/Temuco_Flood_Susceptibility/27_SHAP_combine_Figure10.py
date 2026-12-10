# -*- coding: utf-8 -*-
r"""
TEMUCO - FIGURE 10: COMBINE THE THREE SHAP RESULTS
Run AFTER 11a (RF), 11b (XGBoost) and 11c (CNN). Reads the .npz files they saved.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = Path(r"F:\my map\flood temuco\Figures")
ITEMS = [("Random Forest", "RF"), ("XGBoost", "XGBoost"), ("CNN (XGBoost surrogate)", "CNN")]

data = {}
for name, tag in ITEMS:
    p = FIG / f"SHAP_{tag}.npz"
    if not p.exists():
        print("Missing:", p, "- run its script first")
        continue
    z = np.load(p, allow_pickle=True)
    feats = list(z["features"])
    data[name] = (z["shap"], pd.DataFrame(z["X"], columns=feats))
if not data:
    raise SystemExit("No SHAP files found.")

n = len(data)
fig = plt.figure(figsize=(7 * n, 9))
for k, (name, (sv, Xi)) in enumerate(data.items(), start=1):
    plt.subplot(1, n, k)
    shap.summary_plot(sv, Xi, max_display=15, show=False, plot_size=None)
    plt.title(f"{name}  (n = {len(Xi):,})", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(FIG / "Figure10_SHAP_Three_Models.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "Figure10_SHAP_Three_Models.pdf", bbox_inches="tight")
plt.close(fig)

rows = []
for name, (sv, Xi) in data.items():
    t = pd.DataFrame({"Model": name, "Feature": list(Xi.columns),
                      "Mean_ABS_SHAP": np.abs(sv).mean(axis=0),
                      "Share_zero_SHAP": (np.abs(sv) < 1e-9).mean(axis=0)})
    t["Rank"] = t["Mean_ABS_SHAP"].rank(ascending=False, method="first").astype(int)
    rows.append(t.sort_values("Rank"))
allt = pd.concat(rows, ignore_index=True)
allt.to_csv(FIG / "Figure10_SHAP_Importance_All_Models.csv", index=False,
            float_format="%.6f", encoding="utf-8-sig")
for name in data:
    print("\n" + name)
    print(allt[allt.Model == name].head(10)[["Rank", "Feature", "Mean_ABS_SHAP",
          "Share_zero_SHAP"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nSaved: Figure10_SHAP_Three_Models.png/.pdf and Figure10_SHAP_Importance_All_Models.csv")
