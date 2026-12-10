"""
TEMUCO - LOCAL COMPARISON AT TWO SITES, IN THE LAYOUT OF FIGURE 14 OF THE BASE PAPER (Feizbahr et al. 2025)

WHAT THE BASE-PAPER FIGURE SHOWS (read from the screenshot and section 3.6)
    Two cases side by side. Case 1 = "Location of DHS BM27 stage sensor", Case 2 = "Location of DHS BM12 stage sensor".
    Every case has two panels of the same small window on an aerial photo, a blue dot at the sensor, and under each panel
    a north arrow, a scale bar (0, 125, 250, 500 meters) and a label:
        (a) XGB Model : only the High (brown) and Very High (red) susceptibility cells are drawn
        (b) BLE Model : the Base Level Engineering flood-depth map (yellow to orange) of the 1 % annual chance floodplain
    The paper compares the XGBoost map with that independent reference map.

WHAT IS DIFFERENT FOR TEMUCO (be honest in the paper about this)
    - There are no flood sensors. Case 1 and Case 2 are the two sites A and B of your Figure 13 (Figure13_Selected_Locations.csv).
    - There is no BLE map (a US product). Panel (b) shows the satellite-derived flood evidence instead
      (any year 2018-2026 in light blue, repeated >= 3 years in dark blue). That is the data the model was trained on,
      so (b) is NOT an independent check like the BLE map in the paper.
      If you have an independent hazard map (for example an official flood-zone raster), put its path in REFERENCE_FILE:
      it is then drawn in panel (b) with a yellow-to-red colour scale, like the BLE panel.
    - SENAPRED critical points inside the window are drawn as cyan triangles in both panels.
    - No aerial photo is used by default: the background is a shaded relief from your DEM (or a true-colour raster you give,
      or Esri tiles with internet and: pip install contextily).

INPUT (ROOT = F:\\my map\\flood temuco; a folder on the command line overrides it)
    data\\ML_Results\\Temuco_Flood_Susceptibility_XGBoost.tif        0-1 susceptibility
    data\\Temuco_Flood_AllYears_WaterFootprint.tif                   flood evidence in at least one year (0/1, 255 = NoData)
    data\\Temuco_Flood_3Plus_WaterFootprint.tif                      evidence in at least 3 years (0/1, 255 = NoData)
    Figures\\Figure13_Selected_Locations.csv                          columns Location, Easting, Northing
    optional: data\\Temuco_DEM.tif, Figures\\SENAPRED_Temuco_High_Flood_Candidates_2026.csv
    Rasters may have different pixel sizes: every layer is resampled by nearest neighbour onto the window grid, so each cell
    keeps its true size (the susceptibility cells look blocky, like the XGB panel of the paper).

OUTPUT (Figures)
    Figure14_Local_Cases_Temuco.png (+ .pdf) and Figure14_Local_Cases_Statistics.csv
    The class limits of "High" (0.6) and "Very High" (0.8) are the equal-interval limits of your Figures 12, 13 and 15.

Install once:  pip install numpy pandas rasterio pyproj matplotlib          (contextily only for Esri tiles)
Run:           python temuco_figure14_local_cases.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

# ----------------------------- SETTINGS (edit these) -----------------------------
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
DATA = ROOT / "data"
ML = DATA / "ML_Results"
FIG = ROOT / "Figures"

XGB_FILE = ML / "Temuco_Flood_Susceptibility_XGBoost.tif"
ALL_YEARS_FILE = DATA / "Temuco_Flood_AllYears_WaterFootprint.tif"
REPEATED_FILE = DATA / "Temuco_Flood_3Plus_WaterFootprint.tif"
SITES_CSV = FIG / "Figure13_Selected_Locations.csv"
SENAPRED_CSV = FIG / "SENAPRED_Temuco_High_Flood_Candidates_2026.csv"
DEM_FILE = DATA / "Temuco_DEM.tif"
BACKGROUND_FILE = None            # a 3-band 8-bit true-colour raster, e.g. Path(r"...\Temuco_S2_RGB_background.tif")
USE_ESRI_TILES = False            # True = Esri World Imagery (internet + contextily); falls back to the relief if it fails
REFERENCE_FILE = None             # independent hazard raster for panel (b); None = flood evidence from the satellite data
REFERENCE_LABEL = "Reference flood map"
SITES_MANUAL = None               # used only if SITES_CSV is missing: [("A", easting, northing), ("B", easting, northing)]

WINDOW_M = 1500                   # side of the square window in metres (the paper shows about 500 m)
GRID_PX = 600                     # pixels of the window grid (WINDOW_M / GRID_PX = metres per grid cell)
HIGH_LIMIT, VERY_HIGH_LIMIT = 0.6, 0.8
SHOW_LEGEND = True

OUT_NAME = "Figure14_Local_Cases_Temuco"
DPI = 400
# ---------------------------------------------------------------------------------

C_HIGH, C_VHIGH = "#c68a1c", "#e8141c"
C_ANY, C_REPEAT = "#7db4ff", "#0b4aa2"
C_SITE = "#4a7fd6"
C_SEN = "#00d5ff"

PANEL_IN = 3.55       # panel size in inches
GAP_IN = 0.18         # between the two panels of a case
CASE_GAP_IN = 0.55    # between the two cases
LEFT_IN, RIGHT_IN, TOP_IN = 0.35, 0.25, 0.55
BAR_H_IN, LABEL_H_IN, LEGEND_H_IN = 0.72, 0.42, 0.78

def nodata_for(src):
    if src.nodata is not None:
        return src.nodata
    kind = np.dtype(src.dtypes[0])
    return 255 if kind == np.uint8 else (65535 if kind == np.uint16 else -9999)

def read_window(path, cx, cy, half, size_px, resampling=Resampling.nearest, bands=(1,)):
    """The window around (cx, cy) as float arrays on a size_px x size_px grid; outside or NoData -> NaN."""
    dst = from_bounds(cx - half, cy - half, cx + half, cy + half, size_px, size_px)
    with rasterio.open(path) as src:
        nd = nodata_for(src)
        with WarpedVRT(src, crs=src.crs, transform=dst, width=size_px, height=size_px, resampling=resampling,
                       nodata=nd) as vrt:
            out = [vrt.read(b, masked=True).astype("float64").filled(np.nan) for b in bands]
    return out[0] if len(bands) == 1 else np.dstack(out)

def hillshade(z, pixel_m):
    if z is None or not np.isfinite(z).any():
        return None
    zz = np.where(np.isfinite(z), z, np.nanmean(z))
    gy, gx = np.gradient(zz, pixel_m, pixel_m)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)

def background(ax, extent, cx, cy, half, crs):
    """Aerial photo substitute: RGB raster, Esri tiles, or shaded relief of the DEM."""
    if BACKGROUND_FILE is not None and Path(BACKGROUND_FILE).exists():
        rgb = read_window(BACKGROUND_FILE, cx, cy, half, GRID_PX, Resampling.bilinear, bands=(1, 2, 3))
        ax.imshow(np.nan_to_num(rgb, nan=255).astype(np.uint8), extent=extent, origin="upper", zorder=0)
        return False
    if USE_ESRI_TILES:
        try:
            import contextily as cx_tiles
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            cx_tiles.add_basemap(ax, crs=crs, source=cx_tiles.providers.Esri.WorldImagery, attribution=False, zorder=0)
            return True
        except Exception as exc:
            print(f"   WARNING: Esri tiles failed ({str(exc)[:70]}); relief used.")
    if DEM_FILE.exists():
        z = read_window(DEM_FILE, cx, cy, half, GRID_PX, Resampling.bilinear)
        hs = hillshade(z, 2 * half / GRID_PX)
        if hs is not None:
            ax.imshow(hs, cmap="gray", vmin=0, vmax=1.15, extent=extent, origin="upper", interpolation="bilinear", zorder=0)
            return False
    ax.set_facecolor("#dcdcdc")
    return False

def nice_length(window_m):
    best = 100
    for length in (100, 200, 250, 500, 1000, 2000, 5000):
        if length <= 0.7 * window_m:
            best = length
    return best

def main():
    for p in (XGB_FILE, ALL_YEARS_FILE, REPEATED_FILE):
        if not Path(p).exists():
            sys.exit(f"File not found: {p}")
    FIG.mkdir(parents=True, exist_ok=True)

    with rasterio.open(XGB_FILE) as src:
        crs = src.crs
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    # ---- the two sites ----
    if Path(SITES_CSV).exists():
        sites_df = pd.read_csv(SITES_CSV)
        for col in ("Location", "Easting", "Northing"):
            if col not in sites_df.columns:
                sys.exit(f"Column '{col}' is missing in {SITES_CSV}")
        sites = [(str(r.Location), float(r.Easting), float(r.Northing))
                 for r in sites_df.sort_values("Location").head(2).itertuples()]
    elif SITES_MANUAL:
        sites = list(SITES_MANUAL)[:2]
    else:
        sys.exit(f"{SITES_CSV} not found. Run the Figure 13 script first or fill SITES_MANUAL.")
    if len(sites) < 2:
        print("WARNING: fewer than two sites; the figure will show only the available cases.")

    # ---- SENAPRED points (optional) ----
    sen_xy = None
    if Path(SENAPRED_CSV).exists():
        sp = pd.read_csv(SENAPRED_CSV, encoding="utf-8-sig")
        if {"Nivel_de_R", "Longitud", "Latitud"} <= set(sp.columns):
            sp = sp[sp["Nivel_de_R"].astype(str).str.strip().isin(["Alto", "Muy Alto"])].dropna(subset=["Longitud", "Latitud"])
            tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            sx, sy = tr.transform(sp["Longitud"].astype(float).to_numpy(), sp["Latitud"].astype(float).to_numpy())
            sen_xy = np.column_stack([sx, sy])

    half = WINDOW_M / 2.0
    cell_m = WINDOW_M / GRID_PX
    cell_ha = cell_m * cell_m / 1e4
    scale_len = nice_length(WINDOW_M)

    # ---- figure geometry in inches ----
    n_cases = len(sites)
    fig_w = LEFT_IN + n_cases * (2 * PANEL_IN + GAP_IN) + (n_cases - 1) * CASE_GAP_IN + RIGHT_IN
    bottom_block = BAR_H_IN + LABEL_H_IN + (LEGEND_H_IN if SHOW_LEGEND else 0.15)
    fig_h = bottom_block + PANEL_IN + TOP_IN
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    fig = plt.figure(figsize=(fig_w, fig_h))

    def frac_rect(x_in, y_in, w_in, h_in):
        return [x_in / fig_w, y_in / fig_h, w_in / fig_w, h_in / fig_h]

    stats = []
    tiles_used = False
    panel_y = bottom_block
    bar_y = panel_y - BAR_H_IN
    label_y = bar_y - 0.05

    for ci, (name, cx, cy) in enumerate(sites):
        print(f"\nCase {ci + 1}: site {name} at ({cx:.0f}, {cy:.0f})")
        extent = (cx - half, cx + half, cy - half, cy + half)
        x_a = LEFT_IN + ci * (2 * PANEL_IN + GAP_IN + CASE_GAP_IN)
        x_b = x_a + PANEL_IN + GAP_IN

        xgb = read_window(XGB_FILE, cx, cy, half, GRID_PX)
        any_ev = read_window(ALL_YEARS_FILE, cx, cy, half, GRID_PX)
        rep_ev = read_window(REPEATED_FILE, cx, cy, half, GRID_PX)
        any_mask = np.isfinite(any_ev) & (any_ev >= 1)
        rep_mask = np.isfinite(rep_ev) & (rep_ev >= 1)
        high = np.isfinite(xgb) & (xgb >= HIGH_LIMIT) & (xgb < VERY_HIGH_LIMIT)
        vhigh = np.isfinite(xgb) & (xgb >= VERY_HIGH_LIMIT)
        hv = high | vhigh

        senap_in = np.empty((0, 2))
        if sen_xy is not None:
            m = (np.abs(sen_xy[:, 0] - cx) <= half) & (np.abs(sen_xy[:, 1] - cy) <= half)
            senap_in = sen_xy[m]

        for panel_index, x_in in enumerate((x_a, x_b)):
            ax = fig.add_axes(frac_rect(x_in, panel_y, PANEL_IN, PANEL_IN))
            tiles_used |= background(ax, extent, cx, cy, half, crs)
            if panel_index == 0:
                for mask, color in ((high, C_HIGH), (vhigh, C_VHIGH)):
                    ax.imshow(np.where(mask, 1.0, np.nan), cmap=ListedColormap([color]), vmin=0, vmax=1, extent=extent,
                              origin="upper", interpolation="nearest", zorder=2)
            elif REFERENCE_FILE is not None and Path(REFERENCE_FILE).exists():
                ref = read_window(REFERENCE_FILE, cx, cy, half, GRID_PX)
                ax.imshow(np.ma.masked_invalid(ref), cmap="YlOrRd", extent=extent, origin="upper",
                          interpolation="nearest", zorder=2)
            else:
                for mask, color in ((any_mask, C_ANY), (rep_mask, C_REPEAT)):
                    ax.imshow(np.where(mask, 1.0, np.nan), cmap=ListedColormap([color]), vmin=0, vmax=1, extent=extent,
                              origin="upper", interpolation="nearest", zorder=2)
            if len(senap_in):
                ax.scatter(senap_in[:, 0], senap_in[:, 1], s=60, c=C_SEN, edgecolors="black", linewidths=0.9,
                           marker="^", zorder=8)
            ax.plot([cx], [cy], marker="o", ms=8, mfc=C_SITE, mec="white", mew=1.2, zorder=9)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.9)

            # under the panel: north arrow, scale bar, label
            bar_ax = fig.add_axes(frac_rect(x_in, bar_y, PANEL_IN, BAR_H_IN))
            bar_ax.set_xlim(0, WINDOW_M)
            bar_ax.set_ylim(0, BAR_H_IN)
            bar_ax.axis("off")
            x0 = 0.24 * WINDOW_M
            bar_ax.add_patch(Rectangle((x0, 0.30), scale_len / 2, 0.08, facecolor="black", edgecolor="black"))
            bar_ax.add_patch(Rectangle((x0 + scale_len / 2, 0.30), scale_len / 2, 0.08, facecolor="white", edgecolor="black"))
            for t in (0, scale_len / 4, scale_len / 2, scale_len):
                bar_ax.text(x0 + t, 0.42, f"{t:g}", ha="center", va="bottom", fontsize=10)
            bar_ax.text(x0, 0.26, "Meters", ha="left", va="top", fontsize=10, fontweight="bold")
            to_fig = Affine2D().translate(x_in, bar_y) + fig.dpi_scale_trans    # absolute inches of this bar axes
            fig.add_artist(Polygon([(0.30, 0.52), (0.18, 0.04), (0.30, 0.15)], closed=True, facecolor="black",
                                   edgecolor="black", transform=to_fig))
            fig.add_artist(Polygon([(0.30, 0.52), (0.42, 0.04), (0.30, 0.15)], closed=True, facecolor="white",
                                   edgecolor="black", transform=to_fig))
            fig.text((x_in + 0.30) / fig_w, (bar_y + 0.54) / fig_h, "N", ha="center", va="bottom", fontsize=17)
            if panel_index == 0:
                label = r"$\bf{(a)}$ XGB Model"
            else:
                label = r"$\bf{(b)}$ " + (REFERENCE_LABEL if REFERENCE_FILE is not None and Path(REFERENCE_FILE).exists()
                                          else "Flood evidence")
            fig.text((x_in + PANEL_IN / 2) / fig_w, label_y / fig_h, label, ha="center", va="top", fontsize=14)

        lon, lat = to_ll.transform(cx, cy)
        fig.text((x_a + PANEL_IN + GAP_IN / 2) / fig_w, (panel_y + PANEL_IN + 0.12) / fig_h,
                 rf"$\bf{{Case\ {ci + 1}.}}$ Location of site {name} ({lat:.4f}, {lon:.4f})",
                 ha="center", va="bottom", fontsize=14)

        # ---- statistics of this window ----
        valid = np.isfinite(xgb)
        n_valid = max(int(valid.sum()), 1)
        row = {"Site": name, "Window_m": WINDOW_M, "Grid_cell_m": round(cell_m, 3),
               "XGB_High_or_VeryHigh_percent_of_window": round(100.0 * hv.sum() / n_valid, 2),
               "XGB_VeryHigh_percent_of_window": round(100.0 * vhigh.sum() / n_valid, 2),
               "Repeated_evidence_ha": round(float(rep_mask.sum()) * cell_ha, 3),
               "Repeated_evidence_in_High_VeryHigh_percent":
                   round(100.0 * (rep_mask & hv).sum() / max(rep_mask.sum(), 1), 2) if rep_mask.any() else np.nan,
               "Anyyear_evidence_ha": round(float(any_mask.sum()) * cell_ha, 3),
               "Anyyear_evidence_in_High_VeryHigh_percent":
                   round(100.0 * (any_mask & hv).sum() / max(any_mask.sum(), 1), 2) if any_mask.any() else np.nan,
               "SENAPRED_points_in_window": int(len(senap_in))}
        if len(senap_in):
            cols = np.clip(((senap_in[:, 0] - extent[0]) / (2 * half) * GRID_PX).astype(int), 0, GRID_PX - 1)
            rows = np.clip(((extent[3] - senap_in[:, 1]) / (2 * half) * GRID_PX).astype(int), 0, GRID_PX - 1)
            vals = xgb[rows, cols]
            row["SENAPRED_in_High_VeryHigh"] = int(np.nansum(vals >= HIGH_LIMIT))
        else:
            row["SENAPRED_in_High_VeryHigh"] = 0
        stats.append(row)
        for k, v in row.items():
            print(f"   {k}: {v}")

    # ---- legend line at the bottom ----
    if SHOW_LEGEND:
        handles = [Patch(fc=C_HIGH, label="High susceptible areas"), Patch(fc=C_VHIGH, label="Very high susceptible areas")]
        if REFERENCE_FILE is None or not Path(REFERENCE_FILE).exists():
            handles += [Patch(fc=C_ANY, label="Flood evidence in any year (2018-2026)"),
                        Patch(fc=C_REPEAT, label="Repeated flood evidence (>= 3 years)")]
        handles.append(Line2D([], [], marker="o", ls="", mfc=C_SITE, mec="white", ms=9, label="Site centre"))
        if sen_xy is not None:
            handles.append(Line2D([], [], marker="^", ls="", mfc=C_SEN, mec="black", ms=9, label="SENAPRED critical point"))
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), fontsize=11, frameon=True,
                   edgecolor="black", fancybox=False, bbox_to_anchor=(0.5, 0.012))
    if tiles_used:
        fig.text(0.995, 0.004, "Imagery: Esri, Maxar, Earthstar Geographics", fontsize=8, ha="right", va="bottom")

    png = FIG / f"{OUT_NAME}.png"
    fig.savefig(png, dpi=DPI)
    fig.savefig(FIG / f"{OUT_NAME}.pdf")
    plt.close(fig)
    pd.DataFrame(stats).to_csv(FIG / "Figure14_Local_Cases_Statistics.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved:\n  {png}\n  {FIG / 'Figure14_Local_Cases_Statistics.csv'}")
    print("Suggested caption: Figure 14. Comparison of the XGBoost susceptibility map and the satellite-derived flood evidence "
          "around two sites (A and B) in Temuco, Chile; the cyan triangles are SENAPRED critical points.")
    print("Background: shaded relief of the DEM unless an RGB raster or Esri tiles were set (it is not an aerial photo).")

if __name__ == "__main__":
    main()
