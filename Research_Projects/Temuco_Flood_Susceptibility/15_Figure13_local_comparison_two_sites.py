# -*- coding: utf-8 -*-
r"""
TEMUCO - LOCAL COMPARISON AT TWO SITES (layout of the base-paper "Case 1 / Case 2" figure)

Base paper: stage sensors BM27 and BM12 on an aerial photo.
Here there are NO sensors, so Case 1 / Case 2 are the two sites A and B selected by
script 08 (file Figure13_Selected_Locations.csv, columns Location, Easting, Northing).

Panels (each row = one site, same extent in every panel)
  (a) Flood events      : blue  = water/footprint evidence in any year 2018-2026
                          green = repeated evidence (>= 3 years)
  (b) CNN, (c) RF, (d) XGBoost, (e) Frequency Ratio
                          only the classes High (0.6-0.8) and Very High (>= 0.8) are drawn,
                          like the base figure; everything else is left transparent.
Background: shaded relief from the DEM (no aerial photo is available offline).
            Set USE_ONLINE_BASEMAP = True to try Esri World Imagery (needs: pip install
            contextily, and internet). If it fails the relief is used automatically.
Extra marker: SENAPRED critical points that fall inside the window (blue dots), if the csv exists.

Outputs (F:\my map\flood temuco\Figures)
  Figure13_Local_Cases_Temuco.png / .pdf
  Figure13_Local_Cases_Statistics.csv
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds, bounds as window_bounds
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
DATA = ROOT / "data"
ML = DATA / "ML_Results"
FIG = ROOT / "Figures"

SITES_CSV = FIG / "Figure13_Selected_Locations.csv"
SENAPRED_CSV = FIG / "SENAPRED_Temuco_High_Flood_Candidates_2026.csv"
DEM = DATA / "Temuco_DEM.tif"
ALL_YEARS = DATA / "Temuco_Flood_AllYears_WaterFootprint.tif"       # 1 water, 2 footprint, 3 both
THREE_PLUS = DATA / "Temuco_Flood_3Plus_WaterFootprint.tif"          # 1 = repeated (>=3 years)

MODELS = [                                   # panel order (a is flood events)
    ("CNN", ML / "Temuco_Flood_Susceptibility_CNN.tif"),
    ("RF", ML / "Temuco_Flood_Susceptibility_RF.tif"),
    ("XGBoost", ML / "Temuco_Flood_Susceptibility_XGBoost.tif"),
    ("Frequency Ratio", ML / "Temuco_Flood_Susceptibility_FR.tif"),
]
INCLUDE_FR = True            # False -> exactly the three models of the base paper
HALF_SIZE = 750.0            # metres from the site centre to the window edge (window = 1500 m)
SCALE_BAR_M = 500            # length of the scale bar
USE_ONLINE_BASEMAP = False

C_HIGH, C_VHIGH = "#c8860a", "#e8141c"
C_POND, C_REPEAT = "#1f6fff", "#5ccf3c"

# ------------------------------------------------------------------ raster I/O
def read_window(path, cx, cy, half):
    """Return (array, extent) of the window centred on (cx, cy); values outside -> NaN."""
    with rasterio.open(path) as src:
        win = from_bounds(cx - half, cy - half, cx + half, cy + half, transform=src.transform)
        arr = src.read(1, window=win, boundless=True, fill_value=np.nan if
                       np.issubdtype(np.dtype(src.dtypes[0]), np.floating) else 0).astype("float64")
        left, bottom, right, top = window_bounds(win, src.transform)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    return arr, (left, right, bottom, top)

def sample_raster(path, xs, ys):
    """Nearest-pixel values of a raster at map coordinates (NaN outside / nodata)."""
    with rasterio.open(path) as src:
        # vectorised x,y -> row,col with the inverse affine (src.index() fails on arrays
        # in recent rasterio versions)
        inv = ~src.transform
        xs = np.asarray(xs, dtype="float64"); ys = np.asarray(ys, dtype="float64")
        c = np.floor(inv.a * xs + inv.b * ys + inv.c).astype(int)
        r = np.floor(inv.d * xs + inv.e * ys + inv.f).astype(int)
        ok = (r >= 0) & (r < src.height) & (c >= 0) & (c < src.width)
        out = np.full(len(xs), np.nan)
        band = src.read(1).astype("float64")
        out[ok] = band[r[ok], c[ok]]
        if src.nodata is not None:
            out[out == src.nodata] = np.nan
    return out

def hillshade(z, extent):
    if z is None or not np.isfinite(z).any():
        return None
    px = (extent[1] - extent[0]) / z.shape[1]
    py = (extent[3] - extent[2]) / z.shape[0]
    zz = np.where(np.isfinite(z), z, np.nanmean(z))
    gy, gx = np.gradient(zz, py, px)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)

def draw_background(ax, extent, dem_arr, crs):
    if USE_ONLINE_BASEMAP:
        try:
            import contextily as cx_
            ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
            cx_.add_basemap(ax, crs=crs, source=cx_.providers.Esri.WorldImagery, attribution=False)
            return
        except Exception as e:
            print("   online basemap failed, using relief:", str(e)[:80])
    hs = hillshade(dem_arr, extent)
    if hs is None:
        ax.set_facecolor("#dddddd")
    else:
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1.15, extent=extent, origin="upper",
                  interpolation="bilinear", zorder=0)

def panel_frame(ax, extent):
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)

def scale_bar(ax, extent, length=SCALE_BAR_M):
    x0 = extent[0] + 0.05 * (extent[1] - extent[0])
    y0 = extent[2] + 0.06 * (extent[3] - extent[2])
    h = 0.012 * (extent[3] - extent[2])
    ax.add_patch(plt.Rectangle((x0, y0), length / 2, h, fc="black", ec="black", zorder=9))
    ax.add_patch(plt.Rectangle((x0 + length / 2, y0), length / 2, h, fc="white", ec="black", zorder=9))
    ax.text(x0, y0 + 2.2 * h, "0", fontsize=8, ha="center", zorder=9, color="white",
            bbox=dict(fc="black", ec="none", pad=1, alpha=0.55))
    ax.text(x0 + length, y0 + 2.2 * h, f"{length} m", fontsize=8, ha="center", zorder=9, color="white",
            bbox=dict(fc="black", ec="none", pad=1, alpha=0.55))

# ------------------------------------------------------------------------ main
def main():
    models = MODELS if INCLUDE_FR else MODELS[:3]
    needed = [SITES_CSV, ALL_YEARS, THREE_PLUS] + [p for _, p in models]
    for p in needed:
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing file: {p}   (run script 08 first for the sites csv)")
    FIG.mkdir(parents=True, exist_ok=True)

    sites = pd.read_csv(SITES_CSV)
    for c in ("Location", "Easting", "Northing"):
        if c not in sites.columns:
            raise ValueError(f"Column missing in {SITES_CSV.name}: {c}")
    sites = sites.sort_values("Location").reset_index(drop=True)
    print("Sites:", ", ".join(f"{r.Location} ({r.Easting:.0f}, {r.Northing:.0f})" for r in sites.itertuples()))

    with rasterio.open(ALL_YEARS) as s:
        crs = s.crs

    # SENAPRED points (optional)
    sen_xy = None
    if SENAPRED_CSV.exists():
        sp = pd.read_csv(SENAPRED_CSV, encoding="utf-8-sig")
        sp = sp[sp["Nivel_de_R"].astype(str).str.strip().isin(["Alto", "Muy Alto"])]
        sp = sp.dropna(subset=["Longitud", "Latitud"])
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        sx, sy = tr.transform(sp["Longitud"].astype(float).to_numpy(), sp["Latitud"].astype(float).to_numpy())
        sen_xy = np.column_stack([sx, sy])

    npan = 1 + len(models)
    fig = plt.figure(figsize=(3.25 * npan + 3.0, 3.35 * len(sites) + 1.3))
    gs = GridSpec(len(sites), npan + 1, figure=fig, width_ratios=[1] * npan + [0.95],
                  wspace=0.03, hspace=0.16, left=0.02, right=0.99, top=0.93, bottom=0.07)
    stats = []

    for i, site in enumerate(sites.itertuples()):
        cx, cy, name = float(site.Easting), float(site.Northing), site.Location
        print(f"\nSite {name}")
        dem_arr = dem_ext = None
        if DEM.exists():
            dem_arr, dem_ext = read_window(DEM, cx, cy, HALF_SIZE)
        extent = (cx - HALF_SIZE, cx + HALF_SIZE, cy - HALF_SIZE, cy + HALF_SIZE)

        # ---- (a) flood events
        ax = fig.add_subplot(gs[i, 0])
        draw_background(ax, extent, dem_arr, crs)
        allv, ext_a = read_window(ALL_YEARS, cx, cy, HALF_SIZE)
        rep, ext_r = read_window(THREE_PLUS, cx, cy, HALF_SIZE)
        ax.imshow(np.where(allv > 0, 1.0, np.nan), cmap=ListedColormap([C_POND]), vmin=0, vmax=1,
                  extent=ext_a, origin="upper", interpolation="nearest", zorder=2)
        ax.imshow(np.where(rep > 0, 1.0, np.nan), cmap=ListedColormap([C_REPEAT]), vmin=0, vmax=1,
                  extent=ext_r, origin="upper", interpolation="nearest", zorder=3)
        panel_frame(ax, extent)
        scale_bar(ax, extent)
        if i == 0:
            ax.set_title("", fontsize=1)
        ax.text(0.0, 1.015, f"Case {i + 1}. Site {name}  "
                f"({getattr(site, 'Latitude', float('nan')):.4f}, {getattr(site, 'Longitude', float('nan')):.4f})",
                transform=ax.transAxes, fontsize=11, fontweight="bold", ha="left", va="bottom")
        if i == len(sites) - 1:
            ax.set_xlabel("(a) Flood events", fontsize=11, fontweight="bold", labelpad=8)

        # reference flood pixels for statistics (repeated evidence), sampled on their own grid
        rr, cc = np.where(rep > 0)
        ex0, ex1, ey0, ey1 = ext_r
        px = (ex1 - ex0) / rep.shape[1]; py = (ey1 - ey0) / rep.shape[0]
        fx = ex0 + (cc + 0.5) * px; fy = ey1 - (rr + 0.5) * py
        ar, cr_ = np.where(allv > 0)
        ax_ = ext_a[0] + (cr_ + 0.5) * (ext_a[1] - ext_a[0]) / allv.shape[1]
        ay_ = ext_a[3] - (ar + 0.5) * (ext_a[3] - ext_a[2]) / allv.shape[0]

        # ---- model panels
        for j, (mname, mpath) in enumerate(models, start=1):
            ax = fig.add_subplot(gs[i, j])
            draw_background(ax, extent, dem_arr, crs)
            arr, ext_m = read_window(mpath, cx, cy, HALF_SIZE)
            high = np.where((arr >= 0.6) & (arr < 0.8), 1.0, np.nan)
            vhigh = np.where(arr >= 0.8, 1.0, np.nan)
            ax.imshow(high, cmap=ListedColormap([C_HIGH]), vmin=0, vmax=1, extent=ext_m,
                      origin="upper", interpolation="nearest", zorder=2)
            ax.imshow(vhigh, cmap=ListedColormap([C_VHIGH]), vmin=0, vmax=1, extent=ext_m,
                      origin="upper", interpolation="nearest", zorder=3)
            panel_frame(ax, extent)
            ax.plot([cx], [cy], marker="o", ms=6, mfc="#1f9bff", mec="white", mew=1, zorder=8)
            if sen_xy is not None:
                m = ((np.abs(sen_xy[:, 0] - cx) <= HALF_SIZE) & (np.abs(sen_xy[:, 1] - cy) <= HALF_SIZE))
                if m.any():
                    ax.scatter(sen_xy[m, 0], sen_xy[m, 1], s=34, c="#00d5ff", edgecolors="black",
                               linewidths=0.8, zorder=9, marker="^")
            if i == len(sites) - 1:
                ax.set_xlabel(f"({chr(98 + j - 1)}) {mname} Model", fontsize=11, fontweight="bold", labelpad=8)

            # statistics: share of window area in High+VeryHigh, and recall on flood pixels
            valid = np.isfinite(arr)
            hv_area = float(np.nansum((arr >= 0.6)) / max(valid.sum(), 1) * 100)
            v_rep = sample_raster(mpath, fx, fy) if len(fx) else np.array([])
            v_all = sample_raster(mpath, ax_, ay_) if len(ax_) else np.array([])
            def share(v):
                v = v[np.isfinite(v)]
                return (float((v >= 0.6).mean() * 100) if len(v) else np.nan, len(v))
            s_rep, n_rep = share(v_rep); s_all, n_all = share(v_all)
            stats.append({"Site": name, "Model": mname,
                          "Window_percent_High_or_VeryHigh": hv_area,
                          "Repeated_flood_pixels": n_rep, "Repeated_flood_in_High_VeryHigh_percent": s_rep,
                          "Any_year_flood_pixels": n_all, "Anyyear_flood_in_High_VeryHigh_percent": s_all})
            print(f"  {mname:16s} High+VeryHigh covers {hv_area:5.1f} % of the window | "
                  f"repeated-flood pixels in High/VeryHigh: {s_rep:5.1f} % (n={n_rep})")

    # ---- legend column (north arrow + legend box, like the base figure)
    axl = fig.add_subplot(gs[:, npan]); axl.axis("off")
    axl.set_xlim(0, 1); axl.set_ylim(0, 1)
    axl.annotate("", xy=(0.5, 0.97), xytext=(0.5, 0.74),
                 arrowprops=dict(arrowstyle="-|>", lw=3.5, color="black", mutation_scale=38))
    axl.text(0.5, 0.985, "N", fontsize=26, fontweight="bold", ha="center", va="bottom")
    handles = [
        Line2D([], [], marker="o", ls="", mfc="#1f9bff", mec="white", ms=9, label="Site centre"),
        Patch(fc=C_POND, label="Flood evidence in any\nyear (2018-2026)"),
        Patch(fc=C_REPEAT, label="Repeated flood evidence\n(>= 3 years)"),
        Patch(fc=C_HIGH, label="High susceptible areas"),
        Patch(fc=C_VHIGH, label="Very high susceptible\nareas"),
    ]
    if sen_xy is not None:
        handles.insert(1, Line2D([], [], marker="^", ls="", mfc="#00d5ff", mec="black", ms=9,
                                 label="SENAPRED critical point"))
    leg = axl.legend(handles=handles, loc="lower center", fontsize=10.5, frameon=True,
                     edgecolor="black", fancybox=False, borderpad=0.9, labelspacing=0.9,
                     bbox_to_anchor=(0.5, 0.02))
    leg.get_frame().set_linewidth(1.2)

    out_png = FIG / "Figure13_Local_Cases_Temuco.png"
    fig.savefig(out_png, dpi=500, bbox_inches="tight")
    fig.savefig(FIG / "Figure13_Local_Cases_Temuco.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(stats).to_csv(FIG / "Figure13_Local_Cases_Statistics.csv", index=False,
                               float_format="%.3f", encoding="utf-8-sig")
    print("\nSaved:", out_png)
    print("Saved:", FIG / "Figure13_Local_Cases_Statistics.csv")
    print("Background: DEM relief (not an aerial photo) unless USE_ONLINE_BASEMAP = True.")
    print("DONE.")

if __name__ == "__main__":
    main()
