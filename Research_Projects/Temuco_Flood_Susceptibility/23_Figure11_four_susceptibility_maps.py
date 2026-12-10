"""
TEMUCO - FOUR SUSCEPTIBILITY MAPS IN ONE IMAGE, IN THE LAYOUT OF THE BASE PAPER (Feizbahr et al. 2025, flood susceptibility maps)

WHAT THE BASE-PAPER FIGURE SHOWS (read from the screenshot)
    2 x 2 panels: Random Forest, XGBoost, CNN, Frequency model (top-left, top-right, bottom-left, bottom-right).
    Every panel has its own frame, a title strip "Susceptibility Map - <name> Model", the map on a basemap with the study
    area boundary, a white legend box with a north arrow, the model name and five classes
    (Very Low ... Very High Susceptibility, dark green - light green - yellow - orange - red),
    and a scale bar along the bottom with the ticks 0, 12.5, 25, 50, 75, 100 Km (that is 0, L/8, L/4, L/2, 3L/4, L).
THIS SCRIPT DRAWS THE SAME LAYOUT FOR TEMUCO, from your four susceptibility rasters, and saves ONE image.

INPUT (ML_DIR)
    Temuco_Flood_Susceptibility_RF.tif, _XGBoost.tif, _CNN.tif, _FR.tif   (one band, values 0 to 1, same grid)
    NoData (NaN, -9999, or the nodata tag) is left empty, so the basemap shows outside the study area.

CLASSIFICATION (CLASSIFICATION below)  - read this before you use the figure
    "EQUAL"     the five classes of your Figures 12, 13 and 15: limits 0.2, 0.4, 0.6, 0.8 for every model.
    "QUANTILE"  every model is cut at its own 20 / 40 / 60 / 80 percent quantiles, so each class holds 20 % of the pixels.
                The base paper says (section 3.4) that it used a quantile classification. If you choose this, the class limits
                differ between models and the statistics of Figures 12, 13 and 15 must be recalculated with the same classes.
    The console prints the limits used and the share of every class for every model. Check them before you write the caption.

BASEMAP (BASEMAP below)
    None            plain light grey (works offline).
    "ESRI_STREET" / "ESRI_IMAGERY" / "ESRI_TOPO"
                    Esri tiles like the paper's basemap. Needs internet and: pip install contextily.
                    If you publish the figure, keep the attribution "Esri". If the tiles cannot be loaded the script says so and
                    uses the grey background.
    a Path          a 3-band 8-bit true-colour raster (for example Temuco_S2_RGB_background.tif).

OUTPUT (OUT_DIR): Figure11_Temuco_Four_Susceptibility_Maps_paper_style.png (+ .pdf), and
                  Figure11_class_statistics.csv (limits, pixels, percent and area of every class of every model)

Install once:  pip install numpy rasterio matplotlib          (geopandas only with SHP_PATH, contextily only with a tile basemap)
Run:           python temuco_figure11_paper_style.py
               python temuco_figure11_paper_style.py "D:\\other\\folder"      (a folder on the command line overrides ML_DIR)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle

# ----------------------------- SETTINGS (edit these) -----------------------------
ML_DIR = Path(r"F:\my map\flood temuco\data\ML_Results")
MODELS = [                                     # (name used in the title and the legend, raster file)
    ("Random Forest", "Temuco_Flood_Susceptibility_RF.tif"),
    ("XGBoost", "Temuco_Flood_Susceptibility_XGBoost.tif"),
    ("CNN", "Temuco_Flood_Susceptibility_CNN.tif"),
    ("Frequency", "Temuco_Flood_Susceptibility_FR.tif"),
]
CLASSIFICATION = "EQUAL"                       # "EQUAL" or "QUANTILE" (see the text above)
EQUAL_BREAKS = (0.2, 0.4, 0.6, 0.8)
CLASS_NAMES = ["Very Low Susceptibility", "Low Susceptibility", "Moderate Susceptibility",
               "High Susceptibility", "Very High Susceptibility"]
CLASS_COLORS = ["#1b7f2a", "#6dbf3b", "#ffd21f", "#f28a1b", "#e3181f"]   # dark green ... red, as in the paper figure

BASEMAP = None                                 # None, "ESRI_STREET", "ESRI_IMAGERY", "ESRI_TOPO" or Path(...) of an RGB raster
SHP_PATH = None                                # e.g. Path(r"F:\my map\flood temuco\boundery\Temuco_Final_Boundary.shp")
TITLE = "Susceptibility Map - {name} Model"

OUT_DIR = None                                 # None = ML_DIR.parent / "Figures"
OUT_NAME = "Figure11_Temuco_Four_Susceptibility_Maps_paper_style"
DPI = 300
PANEL_WIDTH_IN = 7.4                           # width of one panel in inches
# ---------------------------------------------------------------------------------

HEAD = 0.075            # title strip, as a fraction of the map height
FOOT = 0.095            # scale-bar strip, as a fraction of the map height
BOX_W, BOX_H = 0.34, 0.42    # legend box, as a fraction of the map width / height
FRAME = "black"

def load_models(ml_dir):
    arrays = {}
    ref = None
    for name, fname in MODELS:
        p = ml_dir / fname
        if not p.exists():
            sys.exit(f"File not found: {p}")
        with rasterio.open(p) as src:
            meta = {"width": src.width, "height": src.height, "transform": src.transform, "crs": src.crs}
            arr = src.read(1, masked=True).astype("float64").filled(np.nan)
        arr[~np.isfinite(arr)] = np.nan
        arr[arr <= -9000] = np.nan
        if ref is None:
            ref = meta
        elif (meta["width"], meta["height"]) != (ref["width"], ref["height"]) or meta["transform"] != ref["transform"] \
                or meta["crs"] != ref["crs"]:
            sys.exit(f"{fname} is not on the same grid as {MODELS[0][1]}. Align the four rasters first.")
        if np.nanmax(arr) > 1.0001 or np.nanmin(arr) < -0.0001:
            print(f"WARNING: {name} has values outside 0-1 ({np.nanmin(arr):.4g} to {np.nanmax(arr):.4g}); "
                  f"EQUAL classes assume 0-1.")
        arrays[name] = arr
    return arrays, ref

def classify(arr):
    """Class index 0..4 for valid pixels, -1 for empty pixels, and the four class limits used."""
    valid = np.isfinite(arr)
    values = arr[valid]
    if CLASSIFICATION == "QUANTILE":
        limits = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    elif CLASSIFICATION == "EQUAL":
        limits = np.array(EQUAL_BREAKS, dtype=float)
    else:
        sys.exit('CLASSIFICATION must be "EQUAL" or "QUANTILE".')
    cls = np.full(arr.shape, -1, dtype=np.int8)
    cls[valid] = np.digitize(values, limits, right=False)
    return cls, limits

def to_rgba(cls):
    rgba = np.zeros(cls.shape + (4,), dtype=np.uint8)
    for k, color in enumerate(CLASS_COLORS):
        rgba[cls == k] = [int(round(255 * c)) for c in to_rgb(color)] + [255]
    return rgba

def read_background_file(path, ref):
    with rasterio.open(path) as src:
        with WarpedVRT(src, crs=ref["crs"], transform=ref["transform"], width=ref["width"],
                       height=ref["height"], resampling=Resampling.bilinear) as vrt:
            arr = vrt.read([1, 2, 3])
    return np.moveaxis(arr, 0, -1)

def choose_corner(valid):
    """Corner of the map where the legend box covers the fewest valid pixels: (row, col, name)."""
    h, w = valid.shape
    bw, bh = int(w * BOX_W), int(h * BOX_H)
    mw, mh = int(w * 0.02), int(h * 0.02)
    corners = {
        "lower right": (h - bh - mh, w - bw - mw),
        "upper right": (mh, w - bw - mw),
        "lower left": (h - bh - mh, mw),
        "upper left": (mh, mw),
    }
    best = min(corners, key=lambda k: valid[corners[k][0]:corners[k][0] + bh, corners[k][1]:corners[k][1] + bw].mean())
    return corners[best][0], corners[best][1], best

def nice_scale_km(width_m):
    best = 8
    for length in (8, 16, 24, 32, 40, 48, 64, 80, 100):
        if length * 1000 <= 0.92 * width_m:
            best = length
    return best

def draw_basemap(ax, ref, extent):
    """Returns True when tiles were drawn (so the attribution can be printed)."""
    if BASEMAP is None:
        ax.set_facecolor("#e9ecef")
        return False
    if isinstance(BASEMAP, Path):
        if not BASEMAP.exists():
            print(f"WARNING: background file not found: {BASEMAP}; grey background used.")
            ax.set_facecolor("#e9ecef")
            return False
        ax.imshow(read_background_file(BASEMAP, ref), extent=extent, origin="upper", zorder=0)
        return False
    try:
        import contextily as cx
        providers = {"ESRI_STREET": cx.providers.Esri.WorldStreetMap,
                     "ESRI_IMAGERY": cx.providers.Esri.WorldImagery,
                     "ESRI_TOPO": cx.providers.Esri.WorldTopoMap}
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        cx.add_basemap(ax, crs=ref["crs"].to_string(), source=providers[BASEMAP], attribution=False, zorder=0)
        return True
    except Exception as exc:  # no internet, no contextily, unknown key ...
        print(f"WARNING: the basemap could not be loaded ({exc}); grey background used.")
        ax.set_facecolor("#e9ecef")
        return False

def main():
    ml_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ML_DIR
    out_dir = Path(OUT_DIR) if OUT_DIR else ml_dir.parent / "Figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays, ref = load_models(ml_dir)
    px = abs(ref["transform"].a)
    tr = ref["transform"]
    left, top = tr.c, tr.f
    right, bottom = left + ref["width"] * px, top - ref["height"] * px
    extent = (left, right, bottom, top)
    width_m, height_m = right - left, top - bottom
    pixel_km2 = px * px / 1e6

    union_valid = np.zeros((ref["height"], ref["width"]), dtype=bool)
    classes, limits_used = {}, {}
    for name, _ in MODELS:
        classes[name], limits_used[name] = classify(arrays[name])
        union_valid |= classes[name] >= 0

    print(f"Classification: {CLASSIFICATION}")
    stats_rows = []
    for name, _ in MODELS:
        cls = classes[name]
        n_valid = int((cls >= 0).sum())
        counts = np.bincount(cls[cls >= 0], minlength=5)
        print(f"\n{name}: limits {', '.join(f'{v:.4f}' for v in limits_used[name])}; valid pixels {n_valid:,} "
              f"({n_valid * pixel_km2:.1f} km2)")
        for k, cname in enumerate(CLASS_NAMES):
            share = 100.0 * counts[k] / max(1, n_valid)
            print(f"   {cname:26s} {counts[k]:>10,d}  {share:6.2f} %")
            stats_rows.append([name, CLASSIFICATION, cname, f"{limits_used[name][k - 1]:.6f}" if k > 0 else "",
                               f"{limits_used[name][k]:.6f}" if k < 4 else "", int(counts[k]),
                               round(share, 4), round(counts[k] * pixel_km2, 4)])
    with open(out_dir / "Figure11_class_statistics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Classification", "Class", "Lower_limit", "Upper_limit", "Pixels", "Percent", "Area_km2"])
        w.writerows(stats_rows)

    # ---------------- figure ----------------
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    panel_h_in = PANEL_WIDTH_IN * height_m * (1 + HEAD + FOOT) / width_m
    fig_w, fig_h = 2 * PANEL_WIDTH_IN + 0.12, 2 * panel_h_in + 0.12
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(2, 2, left=0.003, right=0.997, bottom=0.003, top=0.997, wspace=0.012, hspace=0.012)

    # boundary: shapefile, or the outline of the study-area mask
    boundary_gdf = None
    if SHP_PATH is not None and Path(SHP_PATH).exists():
        import geopandas as gpd
        boundary_gdf = gpd.read_file(SHP_PATH).to_crs(ref["crs"])
    step = max(1, int(round(ref["width"] / 900)))
    ins_ds = union_valid[::step, ::step].astype(float)
    cx_ = left + (np.arange(ins_ds.shape[1]) + 0.5) * px * step
    cy_ = bottom + (np.arange(ins_ds.shape[0]) + 0.5) * px * step

    row0, col0, corner = choose_corner(union_valid)
    print(f"\nLegend box placed in the {corner} corner (the corner with the fewest valid pixels).")
    box_w_m, box_h_m = BOX_W * width_m, BOX_H * height_m
    box_x = left + col0 * px
    box_y = (top - row0 * px) - box_h_m                  # bottom of the box

    length_km = nice_scale_km(width_m)
    ticks_km = [0, length_km / 8, length_km / 4, length_km / 2, 3 * length_km / 4, length_km]
    tiles_used = False

    for i, (name, _) in enumerate(MODELS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        tiles_used |= draw_basemap(ax, ref, extent)
        ax.imshow(to_rgba(classes[name]), extent=extent, origin="upper", interpolation="nearest", zorder=3)
        if boundary_gdf is not None:
            boundary_gdf.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.8, zorder=4)
        else:
            ax.contour(cx_, cy_, np.flipud(ins_ds), levels=[0.5], colors=["#4a4a4a"], linewidths=0.8, zorder=4)

        head_m, foot_m = HEAD * height_m, FOOT * height_m
        ax.set_xlim(left, right)
        ax.set_ylim(bottom - foot_m, top + head_m)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FRAME)
            sp.set_linewidth(1.3)

        # title strip and scale-bar strip (white bands above and below the map)
        ax.add_patch(Rectangle((left, top), width_m, head_m, facecolor="white", edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((left, bottom - foot_m), width_m, foot_m, facecolor="white", edgecolor="none", zorder=5))
        ax.plot([left, right], [top, top], color=FRAME, linewidth=0.8, zorder=6)
        ax.plot([left, right], [bottom, bottom], color=FRAME, linewidth=0.8, zorder=6)
        ax.text(left + width_m / 2, top + head_m / 2, TITLE.format(name=name), ha="center", va="center",
                fontsize=15, zorder=6)

        # scale bar along the bottom: alternating black / white segments, labels below, "Km" at the end
        x0 = left + 0.02 * width_m
        bar_y = bottom - 0.42 * foot_m
        bar_h = 0.17 * foot_m
        for j in range(len(ticks_km) - 1):
            ax.add_patch(Rectangle((x0 + ticks_km[j] * 1000, bar_y), (ticks_km[j + 1] - ticks_km[j]) * 1000, bar_h,
                                   facecolor="black" if j % 2 == 0 else "white", edgecolor="black", linewidth=0.8,
                                   zorder=6))
        for t in ticks_km:
            ax.text(x0 + t * 1000, bar_y - 0.12 * foot_m, f"{t:g}", ha="center", va="top", fontsize=9, zorder=6)
        ax.text(x0 + length_km * 1000 + 0.015 * width_m, bar_y - 0.12 * foot_m, "Km", ha="left", va="top",
                fontsize=9, zorder=6)

        # legend box: north arrow, model name and the five classes
        ax.add_patch(Rectangle((box_x, box_y), box_w_m, box_h_m, facecolor="white", edgecolor="black",
                               linewidth=1.0, zorder=7))
        cxa = box_x + 0.15 * box_w_m
        ax.text(cxa, box_y + 0.975 * box_h_m, "N", ha="center", va="top", fontsize=18, zorder=8)
        tip = box_y + 0.77 * box_h_m
        arrow_h = 0.27 * box_h_m
        arrow_w = 0.40 * arrow_h
        base = tip - arrow_h
        ax.add_patch(Polygon([(cxa, tip), (cxa - arrow_w / 2, base), (cxa, base + 0.22 * arrow_h)], closed=True,
                             facecolor="black", edgecolor="black", zorder=8))
        ax.add_patch(Polygon([(cxa, tip), (cxa + arrow_w / 2, base), (cxa, base + 0.22 * arrow_h)], closed=True,
                             facecolor="white", edgecolor="black", zorder=8))
        ax.text(box_x + 0.07 * box_w_m, box_y + 0.50 * box_h_m, name, ha="left", va="center", fontsize=10, zorder=8)
        for k, (cname, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
            frac_from_top = 0.55 + 0.085 * k + 0.04
            y = box_y + box_h_m * (1 - frac_from_top)
            ax.plot([box_x + 0.07 * box_w_m, box_x + 0.22 * box_w_m], [y, y], color=color, linewidth=3.4,
                    solid_capstyle="butt", zorder=8)
            ax.text(box_x + 0.26 * box_w_m, y, cname, ha="left", va="center", fontsize=8.5, zorder=8)

    if tiles_used:
        fig.text(0.995, 0.004, "Basemap: Esri", fontsize=8, ha="right", va="bottom")

    png = out_dir / f"{OUT_NAME}.png"
    pdf = out_dir / f"{OUT_NAME}.pdf"
    fig.savefig(png, dpi=DPI)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"\nSaved:\n  {png}\n  {pdf}\n  {out_dir / 'Figure11_class_statistics.csv'}")

if __name__ == "__main__":
    main()
