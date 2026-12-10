# -*- coding: utf-8 -*-
r"""
TEMUCO - XGBOOST SUSCEPTIBILITY vs JRC RIVER FLOOD HAZARD MAP (100-year depth)
Equivalent of the base-paper figure "XGBoost vs BLE_DEP0_2PCT" (Case 1 / Case 2).

Files it looks for (first folder that has them):
  F:\my map\flood temuco\data\New folder\Temuco_JRC_RP100_depth*.tif      JRC depth (m)
  F:\my map\flood temuco\data\New folder\Temuco_JRC_RP100_coverage*.tif   JRC coverage mask (optional)
  F:\my map\flood temuco\data\ML_Results\Temuco_Flood_Susceptibility_XGBoost.tif
  F:\my map\flood temuco\Figures\Figure13_Selected_Locations.csv           (sites A, B from script 08)
  F:\my map\flood temuco\data\Temuco_DEM.tif                               (optional relief)

The script first PRINTS what is inside the JRC files (CRS, size, value range, unique values of the
coverage file). Coverage > 0 is treated as "JRC has data here"; pixels without coverage are
shown with a white veil and are EXCLUDED from all statistics (they are not counted as "no flood").

Outputs (Figures):
  Figure14_XGBoost_vs_JRC_Flood_Hazard.png / .pdf
  Figure14_XGBoost_vs_JRC_Statistics.csv

JRC maps modelled RIVER flooding (basins >= 500 km2, 90 m). XGBoost learned from observed
surface water / ponding (Sentinel-1 + 2, 30 m). Different phenomena: differences are expected.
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
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\my map\flood temuco")
DATA, ML, FIG = ROOT / "data", ROOT / "data" / "ML_Results", ROOT / "Figures"
SEARCH_DIRS = [DATA / "New folder", ML, DATA]
XGB = ML / "Temuco_Flood_Susceptibility_XGBoost.tif"
SITES_CSV = FIG / "Figure13_Selected_Locations.csv"
DEM = DATA / "Temuco_DEM.tif"

HALF_SIZE = 2000.0       # m from the site centre to the window edge (JRC pixels are 90 m)
SCALE_BAR_M = 1000
MIN_DEPTH = 0.1          # JRC minimum mapped depth (m)
C_HIGH, C_VHIGH = "#c8860a", "#e8141c"
# The exported coverage file only marks pixels where depth > 0 (it is NOT a true data-coverage mask),
# so it is ignored by default: depth 0 inside the downloaded rectangle = "JRC maps no flooding".
USE_COVERAGE_FILE = False


def find_file(stem, required=True):
    for d in SEARCH_DIRS:
        if d.exists():
            hits = sorted((p for p in d.glob(stem + "*") if p.suffix.lower() in (".tif", ".tiff")),
                           key=lambda p: ("_full" not in p.name.lower(), p.name))
            if hits:
                return hits[0]   # files with "_full" in the name are preferred
    if required:
        raise FileNotFoundError(f"No file named {stem}*.tif in: " + " | ".join(map(str, SEARCH_DIRS)))
    return None


# ------------------------------------------------------------------ raster I/O
def describe(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        nod = src.nodata
        v = a[np.isfinite(a)] if nod is None else a[np.isfinite(a) & (a != nod)]
        u = np.unique(v) if v.size else np.array([])
        print(f"  {Path(path).name}")
        print(f"     CRS {src.crs} | size {src.width} x {src.height} | pixel {src.res} | bands {src.count} "
              f"| dtype {src.dtypes[0]} | nodata {nod}")
        if v.size:
            print(f"     value range {v.min():.4g} .. {v.max():.4g} | unique values: "
                  f"{u.tolist() if u.size <= 12 else str(u.size) + ' different values'}")


def read_window(path, cx, cy, half):
    with rasterio.open(path) as src:
        win = from_bounds(cx - half, cy - half, cx + half, cy + half, transform=src.transform)
        fill = np.nan if np.issubdtype(np.dtype(src.dtypes[0]), np.floating) else 0
        arr = src.read(1, window=win, boundless=True, fill_value=fill).astype("float64")
        l, b, r, t = window_bounds(win, src.transform)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    return arr, (l, r, b, t)


def read_all(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        return a, src.transform, src.crs


def read_aligned(path, xcrs, xbounds):
    """Read a raster in the CRS of the XGBoost map. Same CRS: native grid. Otherwise reproject
    (nearest neighbour) to a 90 m grid covering the XGBoost extent. Returns (array, transform)."""
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import Affine
    with rasterio.open(path) as src:
        nod = src.nodata
        if src.crs == xcrs:
            a = src.read(1).astype("float64")
            t = src.transform
            if nod is not None:
                a[a == nod] = np.nan
        else:
            l, b, r, top = xbounds
            res = 90.0
            w, h = int(np.ceil((r - l) / res)), int(np.ceil((top - b) / res))
            t = Affine(res, 0, l, 0, -res, top)
            a = np.full((h, w), np.nan, dtype="float64")
            reproject(source=rasterio.band(src, 1), destination=a, src_nodata=nod, dst_nodata=np.nan,
                      dst_transform=t, dst_crs=xcrs, resampling=Resampling.nearest)
    return a, t


def window_from_array(arr, t, cx, cy, half):
    rx, ry = t.a, -t.e
    c0 = int(np.floor((cx - half - t.c) / rx)); c1 = int(np.ceil((cx + half - t.c) / rx))
    r0 = int(np.floor((t.f - (cy + half)) / ry)); r1 = int(np.ceil((t.f - (cy - half)) / ry))
    out = np.full((r1 - r0, c1 - c0), np.nan)
    rr0, rr1 = max(r0, 0), min(r1, arr.shape[0]); cc0, cc1 = max(c0, 0), min(c1, arr.shape[1])
    if rr1 > rr0 and cc1 > cc0:
        out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = arr[rr0:rr1, cc0:cc1]
    return out, (t.c + c0 * rx, t.c + c1 * rx, t.f - r1 * ry, t.f - r0 * ry)


def pixel_centres(shape, t):
    rows, cols = np.indices(shape)
    return (t.c + (cols + 0.5) * t.a + (rows + 0.5) * t.b,
            t.f + (cols + 0.5) * t.d + (rows + 0.5) * t.e)


def sample_array(arr, t, xs, ys):
    inv = ~t
    c = np.floor(inv.a * xs + inv.b * ys + inv.c).astype(int)
    r = np.floor(inv.d * xs + inv.e * ys + inv.f).astype(int)
    ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
    out = np.full(len(xs), np.nan)
    out[ok] = arr[r[ok], c[ok]]
    return out


def hillshade(z, extent):
    if z is None or not np.isfinite(z).any():
        return None
    px = (extent[1] - extent[0]) / z.shape[1]
    py = (extent[3] - extent[2]) / z.shape[0]
    zz = np.where(np.isfinite(z), z, np.nanmean(z))
    gy, gx = np.gradient(zz, py, px)
    slope, aspect = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)


def frame(ax, extent):
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def north_and_scale(ax, width_m):
    ax.set_xlim(0, width_m); ax.set_ylim(0, 1); ax.axis("off")
    ax.annotate("", xy=(0.05 * width_m, 0.95), xytext=(0.05 * width_m, 0.25),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color="black", mutation_scale=16))
    ax.text(0.05 * width_m, 1.0, "N", ha="center", va="bottom", fontsize=12, fontweight="bold")
    x0, q = 0.28 * width_m, SCALE_BAR_M / 4
    for k in range(4):
        ax.add_patch(plt.Rectangle((x0 + k * q, 0.35), q, 0.16, fc="black" if k % 2 == 0 else "white",
                                   ec="black", lw=0.8))
    for k in (0, 2, 4):
        ax.text(x0 + k * q, 0.22, f"{int(k * q)}", ha="center", va="top", fontsize=8)
    ax.text(x0 + SCALE_BAR_M + 0.04 * width_m, 0.43, "Meters", ha="left", va="center", fontsize=8,
            fontweight="bold")


# ------------------------------------------------------------------------ main
def main():
    for p in (XGB, SITES_CSV):
        if not Path(p).exists():
            raise FileNotFoundError(f"Missing file: {p}")
    depth_path = find_file("Temuco_JRC_RP100_depth")
    cov_path = find_file("Temuco_JRC_RP100_coverage", required=False)
    print("JRC FILES")
    describe(depth_path)
    if cov_path:
        describe(cov_path)
    else:
        print("  (no coverage file: every finite JRC pixel is treated as covered)")

    sites_all = pd.read_csv(SITES_CSV).sort_values("Location").reset_index(drop=True)
    xg, xt, xcrs = read_all(XGB)
    xbounds = (xt.c, xt.c + xg.shape[1] * xt.a, xt.f + xg.shape[0] * xt.e, xt.f)
    dep, jt = read_aligned(depth_path, xcrs, xbounds)
    if cov_path and USE_COVERAGE_FILE:
        cov, ct = read_aligned(cov_path, xcrs, xbounds)
        if cov.shape != dep.shape or abs(ct.c - jt.c) > 1e-6 or abs(ct.f - jt.f) > 1e-6:
            raise ValueError("Depth and coverage files are not on the same grid; export both with the "
                             "same region, scale and CRS.")
        covered = np.isfinite(cov) & (cov > 0)
    else:
        covered = np.isfinite(dep)
    jr = np.where(covered, np.nan_to_num(dep, nan=0.0), np.nan)     # NaN = no JRC data
    print(f"\nPixels inside the downloaded JRC rectangle: {int(covered.sum()):,} of {covered.size:,} | "
          f"pixels with depth >= {MIN_DEPTH} m: {int(np.nansum(jr >= MIN_DEPTH)):,}")

    # ---- Case 1 = centre of the LARGEST connected JRC floodplain patch (auto-selected, not tuned by hand)
    from scipy import ndimage
    lab, nlab = ndimage.label(np.nan_to_num(jr, nan=0.0) >= MIN_DEPTH)
    if nlab == 0:
        raise RuntimeError("No JRC pixel with depth >= %.1f m." % MIN_DEPTH)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
    k = int(np.argmax(sizes)) + 1
    rr, cc = np.nonzero(lab == k)
    cr, ccn = rr.mean(), cc.mean()
    j = int(np.argmin((rr - cr) ** 2 + (cc - ccn) ** 2))          # patch pixel nearest to the centroid
    e1 = jt.c + (cc[j] + 0.5) * jt.a
    n1 = jt.f + (rr[j] + 0.5) * jt.e
    lon1, lat1 = Transformer.from_crs(xcrs, 4326, always_xy=True).transform(e1, n1)
    print(f"\nCase 1 (auto): largest JRC floodplain patch = {int(sizes[k - 1]):,} pixels of 90 m "
          f"({sizes[k - 1] * 0.0081:.1f} km2), of {nlab} patches; centre E {e1:.0f}, N {n1:.0f} "
          f"(lat {lat1:.5f}, lon {lon1:.5f})")
    siteA = sites_all[sites_all["Location"].astype(str).str.upper() == "A"]
    if siteA.empty:
        siteA = sites_all.iloc[[0]]
    sites = pd.DataFrame({"Location": ["JRC floodplain patch", str(siteA.iloc[0]["Location"])],
                          "Easting": [e1, float(siteA.iloc[0]["Easting"])],
                          "Northing": [n1, float(siteA.iloc[0]["Northing"])]})
    sites.assign(Latitude=[lat1, float(siteA.iloc[0]["Latitude"])],
                 Longitude=[lon1, float(siteA.iloc[0]["Longitude"])]).to_csv(
        FIG / "Figure14_Selected_Cases.csv", index=False, encoding="utf-8-sig")

    xs, ys = pixel_centres(xg.shape, xt)
    depth_at_x = sample_array(jr, jt, xs.ravel(), ys.ravel()).reshape(xg.shape)
    valid_xgb = np.isfinite(xg)
    valid = valid_xgb & np.isfinite(depth_at_x)
    hv = valid & (xg >= 0.6)
    flood = valid & (depth_at_x >= MIN_DEPTH)
    print(f"Share of the XGBoost study area covered by JRC: {valid.sum() / max(valid_xgb.sum(), 1) * 100:.1f} %")

    stats = []

    def add(label, mv, mhv, mfl, vals):
        nv, nhv, nfl = int(mv.sum()), int((mv & mhv).sum()), int((mv & mfl).sum())
        both = int((mv & mhv & mfl).sum())
        s = {"Area": label, "Valid_XGB_pixels_30m_with_JRC_coverage": nv,
             "XGB_High_VeryHigh_percent_of_area": nhv / max(nv, 1) * 100,
             "JRC_floodplain_percent_of_area": nfl / max(nv, 1) * 100,
             "JRC_floodplain_inside_XGB_High_VeryHigh_percent": both / max(nfl, 1) * 100 if nfl else np.nan,
             "XGB_High_VeryHigh_inside_JRC_floodplain_percent": both / max(nhv, 1) * 100 if nhv else np.nan,
             "Mean_XGB_in_floodplain": float(np.nanmean(vals[mv & mfl])) if nfl else np.nan,
             "Mean_XGB_outside_floodplain": float(np.nanmean(vals[mv & ~mfl])) if nv - nfl else np.nan}
        stats.append(s)
        f = lambda v: "n/a" if not np.isfinite(v) else f"{v:5.1f} %"
        print(f"{label:12s} | JRC floodplain = {f(s['JRC_floodplain_percent_of_area'])} of area | "
              f"floodplain in XGB High/VeryHigh: {f(s['JRC_floodplain_inside_XGB_High_VeryHigh_percent'])} | "
              f"XGB High/VeryHigh inside floodplain: {f(s['XGB_High_VeryHigh_inside_JRC_floodplain_percent'])} | "
              f"XGB High/VeryHigh = {s['XGB_High_VeryHigh_percent_of_area']:.1f} % of area | "
              f"mean XGB in/out floodplain: {s['Mean_XGB_in_floodplain']:.3f} / {s['Mean_XGB_outside_floodplain']:.3f}")

    print("\nCOMPARISON (XGBoost 30 m grid; JRC depth >= %.1f m; only pixels covered by JRC)" % MIN_DEPTH)
    add("Study area", valid, hv, flood, xg)

    n = len(sites)
    fig = plt.figure(figsize=(4.2 * 2 * n + 1.6, 6.2))
    gs = GridSpec(2, 2 * n + 1, figure=fig, height_ratios=[1, 0.22], width_ratios=[1] * (2 * n) + [0.06],
                  wspace=0.04, hspace=0.06, left=0.02, right=0.93, top=0.86, bottom=0.04)
    pos = jr[np.isfinite(jr) & (jr >= MIN_DEPTH)]
    norm = Normalize(vmin=0, vmax=max(2.0, float(np.percentile(pos, 98))) if pos.size else 2.0)
    cmap = plt.get_cmap("YlGnBu")

    for i, site in enumerate(sites.itertuples()):
        cx, cy = float(site.Easting), float(site.Northing)
        extent = (cx - HALF_SIZE, cx + HALF_SIZE, cy - HALF_SIZE, cy + HALF_SIZE)
        dem_arr = None
        if DEM.exists():
            dem_arr, _ = read_window(DEM, cx, cy, HALF_SIZE)
        hs = hillshade(dem_arr, extent)
        d, ext_d = window_from_array(jr, jt, cx, cy, HALF_SIZE)

        def background(ax):
            if hs is not None:
                ax.imshow(hs, cmap="gray", vmin=0, vmax=1.15, extent=extent, origin="upper", interpolation="bilinear")
            else:
                ax.set_facecolor("#dddddd")

        # (a) XGBoost
        ax = fig.add_subplot(gs[0, 2 * i]); background(ax)
        a, ext_a = read_window(XGB, cx, cy, HALF_SIZE)
        ax.imshow(np.where((a >= 0.6) & (a < 0.8), 1.0, np.nan), cmap=ListedColormap([C_HIGH]), vmin=0, vmax=1,
                  extent=ext_a, origin="upper", interpolation="nearest", zorder=2)
        ax.imshow(np.where(a >= 0.8, 1.0, np.nan), cmap=ListedColormap([C_VHIGH]), vmin=0, vmax=1,
                  extent=ext_a, origin="upper", interpolation="nearest", zorder=3)
        d0 = np.nan_to_num(d, nan=0.0)
        if (d0 >= MIN_DEPTH).any() and (d0 < MIN_DEPTH).any():
            gx_ = np.linspace(ext_d[0], ext_d[1], d.shape[1]); gy_ = np.linspace(ext_d[3], ext_d[2], d.shape[0])
            ax.contour(gx_, gy_, (d0 >= MIN_DEPTH).astype(float), levels=[0.5], colors="#0b5cff",
                       linewidths=1.2, zorder=6)
        ax.plot([cx], [cy], marker="o", ms=6, mfc="#1f9bff", mec="white", mew=1, zorder=8)
        frame(ax, extent)
        ax.text(0.0, 1.03, (f"Case {i + 1}. Largest JRC floodplain patch" if i == 0 else f"Case {i + 1}. Location of site {site.Location}"), transform=ax.transAxes,
                fontsize=12, fontweight="bold", ha="left", va="bottom")
        fig.add_subplot(gs[1, 2 * i]); north_and_scale(fig.axes[-1], 2 * HALF_SIZE)
        fig.axes[-1].text(HALF_SIZE, -0.05, "(a) XGB Model", ha="center", va="top", fontsize=11, fontweight="bold")

        # (b) JRC depth
        ax = fig.add_subplot(gs[0, 2 * i + 1]); background(ax)
        ax.imshow(np.where(d >= MIN_DEPTH, d, np.nan), cmap=cmap, norm=norm, extent=ext_d, origin="upper",
                  interpolation="nearest", zorder=2)
        ax.imshow(np.where(np.isnan(d), 1.0, np.nan), cmap=ListedColormap(["white"]), vmin=0, vmax=1, alpha=0.6,
                  extent=ext_d, origin="upper", interpolation="nearest", zorder=4)
        ax.plot([cx], [cy], marker="o", ms=6, mfc="#1f9bff", mec="white", mew=1, zorder=8)
        frame(ax, extent)
        fig.add_subplot(gs[1, 2 * i + 1]); north_and_scale(fig.axes[-1], 2 * HALF_SIZE)
        fig.axes[-1].text(HALF_SIZE, -0.05, "(b) JRC flood-depth map (100-year)", ha="center", va="top",
                          fontsize=11, fontweight="bold")

        win = (xs >= extent[0]) & (xs <= extent[1]) & (ys >= extent[2]) & (ys <= extent[3])
        print(f"\n{site.Location}: JRC floodplain (depth >= {MIN_DEPTH} m) in the 4x4 km window = "
              f"{np.nansum(d >= MIN_DEPTH) / max(np.isfinite(d).sum(), 1) * 100:.1f} % of its pixels "
              f"({int(np.nansum(d >= MIN_DEPTH))} pixels of 90 m)")
        add(f"Case {i + 1}: {site.Location}", valid & win, hv, flood, xg)

    cax = fig.add_subplot(gs[0, 2 * n])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label="JRC river flood depth, 100-year (m)")
    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="#1f9bff", mec="white", ms=9, label="Site centre"),
        Patch(fc=C_HIGH, label="XGBoost High susceptibility"),
        Patch(fc=C_VHIGH, label="XGBoost Very High susceptibility"),
        Line2D([], [], color="#0b5cff", lw=1.4, label="Edge of JRC floodplain (depth >= 0.1 m)"),
        Patch(fc="white", ec="grey", label="Outside JRC download area"),
    ], loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.47, -0.16))

    FIG.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(stats).to_csv(FIG / "Figure14_XGBoost_vs_JRC_Statistics.csv", index=False,
                               float_format="%.3f", encoding="utf-8-sig")
    print("\nSaved:", FIG / "Figure14_XGBoost_vs_JRC_Statistics.csv")
    out = FIG / "Figure14_XGBoost_vs_JRC_Flood_Hazard.png"
    for dpi in (500, 300, 200):
        try:
            fig.savefig(out, dpi=dpi, bbox_inches="tight")
            print(f"Saved: {out} (dpi {dpi})")
            break
        except OSError as e:
            print(f"Could not write {out} at dpi {dpi}: {e}")
            out = FIG / f"Figure14_XGBoost_vs_JRC_Flood_Hazard_v2_{dpi}.png"
    try:
        fig.savefig(FIG / "Figure14_XGBoost_vs_JRC_Flood_Hazard.pdf", bbox_inches="tight")
    except OSError as e:
        print("PDF not saved:", e)
    plt.close(fig)
    print("DONE. (JRC = modelled river flooding, 90 m; XGBoost = observed ponding, 30 m.)")


if __name__ == "__main__":
    main()
