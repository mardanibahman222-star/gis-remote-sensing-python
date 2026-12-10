"""
TEMUCO: TABLE 3 AND FIGURE 5
Based on the approach of Feizbahr et al. (2025)

Study period: 2018-2026

Input:
    Temuco_Evidence_2018.tif ... Temuco_Evidence_2026.tif

Bands:
    Band 1: Water
    Band 2: Flood footprint
    Band 3: Valid pixels

Water evidence:
    Sentinel-1 (VV) and Sentinel-2 (MNDWI/NDVI)
    Flat ground: S1 OR S2
    Steep ground: S1 AND S2

Footprint:
    Sentinel-2 based

Output:
    Table3_evidence.csv / xlsx / docx
    Table3_water.csv / xlsx / docx
    Figure5_evidence.png / pdf
    Figure5_water.png / pdf
    Figure5_caption_evidence.txt
    Figure5_caption_water.txt
    Table3_both_modes.csv

Changes:
    - Removed all provisional-year labels.
    - Moved panel labels (a) and (b) lower.
    - Increased bottom margin to prevent overlap.
    - Corrected first legend label to "At least 1 occurrence".
"""

import sys
import traceback
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject


# ============================================================
# 1. SETTINGS
# ============================================================

PROJECT_DIR = Path(r"F:\my map\flood temuco")

EVIDENCE_DIR = PROJECT_DIR / "data" / "evidence"

FLOODCLASS_DIR = PROJECT_DIR / "data" / "new data"

BOUNDARY_FILE = (
    PROJECT_DIR / "boundery" / "Temuco_Final_Boundary.shp"
)

RGB_FILE = (
    PROJECT_DIR / "data" / "new data" /
    "Temuco_S2_RGB_background.tif"
)

OUT_DIR = (
    PROJECT_DIR / "Figures" /
    "Table3_Figure5_Temuco"
)

YEARS = list(range(2018, 2027))

MIN_VALID_YEARS = 5

PERSISTENT_YEARS = 7

MIN_REPEAT = 3

MODES = ("evidence", "water")

DPI = 400

TABLE_CAPTION = (
    "Table 3. Number of flood cells based on flood occurrence."
)

MODE_TEXT = {
    "evidence": {
        "row": "Number of flood pixels",
        "short": "flood-pixels",
        "what": (
            "flood evidence (water detected by Sentinel-1 "
            "and Sentinel-2, or a Sentinel-2 surface-change footprint)"
        )
    },

    "water": {
        "row": "Number of water pixels",
        "short": "water-pixels",
        "what": "water pixels detected using Sentinel-1 and Sentinel-2"
    }
}

C_LIGHT = "#bfe3ff"
C_DARK = "#0a4aa6"
C_MID = "#4aa3ff"


# ============================================================
# 2. ERROR HANDLING
# ============================================================

def stop(message):

    print("\nERROR:\n" + str(message))

    sys.exit(1)


# ============================================================
# 3. COUNTING
# ============================================================

def build_counts(
    water,
    foot,
    valid,
    inside,
    mode,
    years=YEARS,
    min_valid=MIN_VALID_YEARS,
    persistent_years=PERSISTENT_YEARS
):

    shape = inside.shape

    n_valid = np.zeros(shape, dtype=np.int16)

    n_water = np.zeros(shape, dtype=np.int16)

    n_event = np.zeros(shape, dtype=np.int16)

    for year in years:

        v = valid[year] & inside

        n_valid += v

        n_water += water[year] & v

        if mode == "evidence":

            event = water[year] | foot[year]

        elif mode == "water":

            event = water[year]

        else:

            stop(f"Unknown counting mode: {mode}")

        n_event += event & v

    persistent = (
        inside &
        (n_water >= persistent_years)
    )

    judged = (
        inside &
        (n_valid >= min_valid) &
        ~persistent
    )

    count = np.where(
        judged,
        n_event,
        0
    ).astype(np.uint8)

    return count, judged, persistent


def table_rows(count, judged, k_max):

    freq = np.bincount(
        count[judged].astype(np.int64),
        minlength=k_max + 1
    )

    return [
        (k, int(freq[k]))
        for k in range(1, k_max + 1)
    ]


# ============================================================
# 4. FILE LOCATION
# ============================================================

def locate(directory, name):

    p = directory / name

    if p.exists():

        return p

    skip = (
        "aligned",
        "rebuilt",
        "resampled",
        "reprojected"
    )

    found = [
        q for q in PROJECT_DIR.rglob(name)
        if not any(x in str(q).lower() for x in skip)
    ]

    if len(found) == 1:

        print(
            f"  Found {name} in: {found[0].parent}"
        )

        return found[0]

    if len(found) > 1:

        stop(
            f"{name} exists in several folders. "
            "Set the correct input directory:\n" +
            "\n".join(str(f) for f in found)
        )

    return None


# ============================================================
# 5. READ EVIDENCE FILES
# ============================================================

def decode_floodclass(cls):

    valid = np.isin(cls, (0, 1, 2, 3))

    water = np.isin(cls, (1, 3))

    foot = np.isin(cls, (2, 3))

    return water, foot, valid


def read_evidence(year):

    path = locate(
        EVIDENCE_DIR,
        f"Temuco_Evidence_{year}.tif"
    )

    if path is not None:

        with rasterio.open(path) as src:

            if src.count < 3:

                stop(
                    f"{path.name} must have 3 bands: "
                    "water, footprint, valid."
                )

            arr = src.read([1, 2, 3])

            grid = {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height
            }

        return (
            arr[0] == 1,
            arr[1] == 1,
            arr[2] == 1,
            grid
        )

    path = locate(
        FLOODCLASS_DIR,
        f"Temuco_FloodClass_{year}.tif"
    )

    if path is not None:

        print(
            f"  {year}: using {path.name} "
            "instead of Evidence file."
        )

        with rasterio.open(path) as src:

            cls = src.read(1)

            grid = {
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height
            }

        water, foot, valid = decode_floodclass(cls)

        return water, foot, valid, grid

    stop(
        f"No input file found for {year}.\n"
        f"Expected:\n"
        f"{EVIDENCE_DIR / f'Temuco_Evidence_{year}.tif'}\n"
        f"or:\n"
        f"{FLOODCLASS_DIR / f'Temuco_FloodClass_{year}.tif'}"
    )


def same_grid(a, b):

    return (
        a["crs"] == b["crs"]
        and a["width"] == b["width"]
        and a["height"] == b["height"]
        and a["transform"] == b["transform"]
    )


# ============================================================
# 6. READ SENTINEL-2 RGB BACKGROUND
# ============================================================

def read_rgb(ref):

    if not RGB_FILE.exists():

        print(
            "WARNING: Sentinel-2 RGB background not found. "
            "A grey background will be used."
        )

        return None

    with rasterio.open(RGB_FILE) as src:

        if src.crs is None or src.count < 3:

            print(
                "WARNING: RGB raster has no CRS or fewer than "
                "three bands."
            )

            return None

        rgb = np.zeros(
            (ref["height"], ref["width"], 3),
            dtype=np.uint8
        )

        for b in range(1, 4):

            dest = np.zeros(
                (ref["height"], ref["width"]),
                dtype=np.float32
            )

            reproject(
                source=src.read(b).astype(np.float32),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=ref["transform"],
                dst_crs=ref["crs"],
                dst_nodata=0,
                resampling=Resampling.bilinear,
                init_dest_nodata=True
            )

            rgb[:, :, b - 1] = np.clip(
                dest,
                0,
                255
            ).astype(np.uint8)

    return rgb


# ============================================================
# 7. TABLE OUTPUTS
# ============================================================

def write_tables(rows, mode, out_dir):

    text = MODE_TEXT[mode]

    wide = pd.DataFrame(
        [[n for _, n in rows]],
        columns=[str(k) for k, _ in rows],
        index=[text["row"]]
    )

    wide.to_csv(
        out_dir / f"Table3_{mode}.csv",
        index_label="Flood Occurrence (Times)",
        encoding="utf-8-sig"
    )

    try:

        wide.to_excel(
            out_dir / f"Table3_{mode}.xlsx",
            sheet_name="Table3",
            index_label="Flood Occurrence (Times)"
        )

    except Exception as e:

        print(
            f"  Excel file skipped: {e}"
        )

    try:

        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt

        doc = Document()

        doc.sections[0].left_margin = Inches(0.6)

        doc.sections[0].right_margin = Inches(0.6)

        run = doc.add_paragraph().add_run(
            TABLE_CAPTION
        )

        run.bold = True

        run.font.size = Pt(10)

        table = doc.add_table(
            rows=2,
            cols=len(rows) + 1
        )

        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        table.cell(0, 0).text = (
            "Flood Occurrence (Times)"
        )

        table.cell(1, 0).text = text["row"]

        for i, (k, n) in enumerate(rows, start=1):

            table.cell(0, i).text = str(k)

            table.cell(1, i).text = f"{n:,}"

        for ri, row in enumerate(table.rows):

            for ci, cell in enumerate(row.cells):

                for para in cell.paragraphs:

                    para.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT
                        if ci == 0
                        else WD_ALIGN_PARAGRAPH.CENTER
                    )

                    for r in para.runs:

                        r.font.size = Pt(9)

                        r.bold = (ri == 0)

                borders = OxmlElement("w:tcBorders")

                for edge, size in (
                    ("top", "12" if ri == 0 else "0"),
                    ("bottom", "6" if ri == 0 else "12")
                ):

                    el = OxmlElement(f"w:{edge}")

                    el.set(qn("w:val"), "single")

                    el.set(qn("w:sz"), size)

                    el.set(qn("w:color"), "000000")

                    borders.append(el)

                cell._tc.get_or_add_tcPr().append(
                    borders
                )

        doc.save(
            out_dir / f"Table3_{mode}.docx"
        )

    except Exception as e:

        print(
            f"  Word file skipped: {e}"
        )


# ============================================================
# 8. MAP COORDINATES
# ============================================================

def format_degree(value):

    sign = "\u2212" if value < 0 else ""

    v = abs(value)

    deg = int(v)

    minutes = int(round((v - deg) * 60))

    if minutes == 60:

        deg += 1

        minutes = 0

    return (
        f"{sign}{deg}\u00b0"
        f"{minutes:02d}\u2032"
    )


def geographic_ticks(extent, crs):

    left, right, bottom, top = extent

    to_ll = Transformer.from_crs(
        crs,
        "EPSG:4326",
        always_xy=True
    )

    to_xy = Transformer.from_crs(
        "EPSG:4326",
        crs,
        always_xy=True
    )

    corners = [
        to_ll.transform(x, y)
        for x in (left, right)
        for y in (bottom, top)
    ]

    lon_min = min(c[0] for c in corners)

    lon_max = max(c[0] for c in corners)

    lat_min = min(c[1] for c in corners)

    lat_max = max(c[1] for c in corners)

    def step_for(span):

        for minutes in (1, 2, 5, 10, 15, 30, 60):

            if span / (minutes / 60) <= 6:

                return minutes / 60

        return 1.0

    lon_step = step_for(lon_max - lon_min)

    lat_step = step_for(lat_max - lat_min)

    xt, xl, yt, yl = [], [], [], []

    lon_values = np.arange(
        np.ceil(lon_min / lon_step) * lon_step,
        lon_max + lon_step * 0.01,
        lon_step
    )

    for lon in lon_values:

        x, _ = to_xy.transform(
            lon,
            (lat_min + lat_max) / 2
        )

        if left <= x <= right:

            xt.append(x)

            xl.append(format_degree(lon))

    lat_values = np.arange(
        np.ceil(lat_min / lat_step) * lat_step,
        lat_max + lat_step * 0.01,
        lat_step
    )

    for lat in lat_values:

        _, y = to_xy.transform(
            (lon_min + lon_max) / 2,
            lat
        )

        if bottom <= y <= top:

            yt.append(y)

            yl.append(format_degree(lat))

    return xt, xl, yt, yl


def nice_km(width_m):

    for km in (20, 10, 5, 2, 1):

        if km * 1000 <= width_m * 0.4:

            return km

    return 1


# ============================================================
# 9. FIGURE 5
# ============================================================

def make_figure(
    count,
    judged,
    ref,
    rgb,
    boundary,
    mode,
    k_max,
    out_dir
):

    text = MODE_TEXT[mode]

    t = ref["transform"]

    left = t.c

    top = t.f

    right = left + ref["width"] * t.a

    bottom = top + ref["height"] * t.e

    extent = (
        left,
        right,
        bottom,
        top
    )

    plt.rcParams["font.family"] = "serif"

    plt.rcParams["font.serif"] = [
        "Times New Roman",
        "DejaVu Serif"
    ]

    fig = plt.figure(
        figsize=(14, 7.4)
    )

    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1, 1, 0.62],
        wspace=0.28,
        left=0.07,
        right=0.98,
        bottom=0.19,
        top=0.95
    )

    ax_a = fig.add_subplot(gs[0])

    ax_b = fig.add_subplot(gs[1])

    ax_l = fig.add_subplot(gs[2])

    cmap_all = LinearSegmentedColormap.from_list(
        "blues_paper",
        [C_LIGHT, C_MID, C_DARK]
    )

    cmap_rep = ListedColormap([C_DARK])

    all_mask = np.ma.masked_where(
        (~judged) | (count < 1),
        count
    )

    rep_mask = np.ma.masked_where(
        (~judged) | (count < MIN_REPEAT),
        np.ones_like(count)
    )

    for ax, arr, cmap, vmin, vmax in (
        (ax_a, all_mask, cmap_all, 1, k_max),
        (ax_b, rep_mask, cmap_rep, 0, 1)
    ):

        if rgb is not None:

            ax.imshow(
                rgb,
                extent=extent,
                origin="upper",
                interpolation="bilinear",
                zorder=0
            )

        else:

            ax.set_facecolor("#ececec")

        ax.imshow(
            arr,
            extent=extent,
            origin="upper",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            zorder=3
        )

        if boundary is not None:

            boundary.boundary.plot(
                ax=ax,
                color="black",
                linewidth=1.0,
                zorder=5
            )

        else:

            ax.contour(
                np.where(judged, 1, 0),
                levels=[0.5],
                colors="black",
                linewidths=0.8,
                origin="upper",
                extent=extent,
                zorder=5
            )

    xt, xl, yt, yl = geographic_ticks(
        extent,
        ref["crs"]
    )

    for ax in (ax_a, ax_b):

        ax.set_xlim(left, right)

        ax.set_ylim(bottom, top)

        ax.set_aspect("equal")

        ax.set_xticks(xt)

        ax.set_xticklabels(
            xl,
            fontsize=7.5
        )

        ax.set_yticks(yt)

        ax.set_yticklabels(
            yl,
            fontsize=7.5,
            rotation=90,
            va="center"
        )

        ax.tick_params(
            direction="out",
            length=3,
            pad=4
        )

    # Panel labels moved lower to avoid coordinate labels.
    ax_a.text(
        0.5,
        -0.19,
        "(a)",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        clip_on=False
    )

    ax_b.text(
        0.5,
        -0.19,
        "(b)",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        clip_on=False
    )

    # Scale bar in panel (a).
    km = nice_km(right - left)

    x0 = left + (right - left) * 0.06

    y0 = bottom + (top - bottom) * 0.06

    ax_a.plot(
        [x0, x0 + km * 1000],
        [y0, y0],
        color="black",
        linewidth=3,
        solid_capstyle="butt",
        zorder=8
    )

    ax_a.text(
        x0 + km * 500,
        y0 + (top - bottom) * 0.015,
        f"{km} km",
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(
            facecolor="white",
            alpha=0.75,
            edgecolor="none"
        ),
        zorder=9
    )

    # North arrow and legend.
    ax_l.axis("off")

    ax_l.annotate(
        "",
        xy=(0.2, 0.90),
        xytext=(0.2, 0.68),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=dict(
            facecolor="black",
            edgecolor="black",
            width=2,
            headwidth=11,
            headlength=14
        )
    )

    ax_l.text(
        0.2,
        0.93,
        "N",
        transform=ax_l.transAxes,
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold"
    )

    handles = [
        Patch(
            facecolor=C_DARK,
            label=f"At least {MIN_REPEAT} times"
        ),

        Patch(
            facecolor=C_MID,
            label="At least 1 occurrence"
        )
    ]

    ax_l.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.25),
        frameon=False,
        fontsize=9
    )

    ax_l.text(
        0.0,
        0.12,
        f"Sentinel-1 + Sentinel-2, "
        f"{YEARS[0]}-{YEARS[-1]}",
        fontsize=8,
        transform=ax_l.transAxes
    )

    # Save figure.
    for ext in ("png", "pdf"):

        out = out_dir / f"Figure5_{mode}.{ext}"

        fig.savefig(
            out,
            dpi=DPI if ext == "png" else None,
            facecolor="white",
            bbox_inches="tight"
        )

        print("  Saved:", out.name)

    plt.close(fig)

    # Caption saved separately; no caption is drawn on the image.
    caption = (
        f"Figure 5. Sentinel-1 and Sentinel-2 "
        f"{YEARS[0]}-{YEARS[-1]}: "
        f"(a) All detected {text['short'].replace('-', ' ')}, "
        f"(b) {text['short'].replace('-', ' ')} "
        f"that repeated at least {MIN_REPEAT} times. "
        f"Counted as {text['what']}."
    )

    (
        out_dir / f"Figure5_caption_{mode}.txt"
    ).write_text(
        caption,
        encoding="utf-8"
    )


# ============================================================
# 10. MAIN
# ============================================================

def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not BOUNDARY_FILE.exists():

        stop(
            f"Boundary shapefile not found:\n{BOUNDARY_FILE}"
        )

    print("=" * 70)

    print(
        "TEMUCO: TABLE 3 AND FIGURE 5 "
        "(Sentinel-1 + Sentinel-2)"
    )

    print("=" * 70)

    water = {}

    foot = {}

    valid = {}

    ref = None

    # Read all nine years.
    for year in YEARS:

        w, f, v, grid = read_evidence(year)

        if ref is None:

            ref = grid

        elif not same_grid(ref, grid):

            stop(
                f"The {year} file is on a different grid."
            )

        water[year] = w

        foot[year] = f

        valid[year] = v

        print(
            f"{year}: "
            f"water {int(w.sum()):,}, "
            f"footprint {int(f.sum()):,}, "
            f"valid {int(v.sum()):,}"
        )

    if ref["transform"].b != 0 or ref["transform"].d != 0:

        stop("Rotated rasters are not supported.")

    # Read study-area boundary.
    boundary = gpd.read_file(
        BOUNDARY_FILE
    )

    if boundary.empty or boundary.crs is None:

        stop(
            "The boundary shapefile is empty or has no CRS."
        )

    boundary = boundary.to_crs(
        ref["crs"]
    )

    geoms = [
        g for g in boundary.geometry
        if g is not None and not g.is_empty
    ]

    inside = geometry_mask(
        geoms,
        out_shape=(
            ref["height"],
            ref["width"]
        ),
        transform=ref["transform"],
        invert=True
    )

    print(
        "Pixels inside the boundary:",
        f"{int(inside.sum()):,}"
    )

    # Read RGB background.
    rgb = read_rgb(ref)

    k_max = len(YEARS)

    both = []

    # Process both counting modes.
    for mode in MODES:

        print(
            f"\n--- MODE: {mode} ---"
        )

        count, judged, persistent = build_counts(
            water,
            foot,
            valid,
            inside,
            mode
        )

        rows = table_rows(
            count,
            judged,
            k_max
        )

        if (
            int(judged.sum()) < 100
            or sum(n for _, n in rows) == 0
        ):

            stop(
                f"Mode {mode}: too few judged or event pixels. "
                "Check the evidence files."
            )

        print(
            f"Judged pixels: {int(judged.sum()):,}"
        )

        print(
            "Removed as permanent water/wetland:",
            f"{int(persistent.sum()):,}"
        )

        print(
            "Flood occurrence (times):",
            " ".join(
                f"{k:>9}"
                for k, _ in rows
            )
        )

        print(
            MODE_TEXT[mode]["row"] + ":",
            " ".join(
                f"{n:>9,}"
                for _, n in rows
            )
        )

        rep = int(
            (judged & (count >= MIN_REPEAT)).sum()
        )

        print(
            f"Repeated at least {MIN_REPEAT} times: "
            f"{rep:,} "
            f"({100 * rep / int(judged.sum()):.2f}% "
            f"of judged pixels)"
        )

        # Save tables.
        write_tables(
            rows,
            mode,
            OUT_DIR
        )

        # Save Figure 5.
        make_figure(
            count,
            judged,
            ref,
            rgb,
            boundary,
            mode,
            k_max,
            OUT_DIR
        )

        both.append(
            pd.DataFrame({
                "mode": mode,
                "flood_occurrence_times": [
                    k for k, _ in rows
                ],
                "number_of_pixels": [
                    n for _, n in rows
                ]
            })
        )

    # Save combined table.
    pd.concat(
        both,
        ignore_index=True
    ).to_csv(
        OUT_DIR / "Table3_both_modes.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)

    print("PROCESS COMPLETED")

    print("=" * 70)

    print(
        "Output folder:",
        OUT_DIR
    )

    for p in sorted(OUT_DIR.iterdir()):

        print("  ", p.name)


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except SystemExit:

        raise

    except Exception:

        print("\nERROR:")

        traceback.print_exc()

        sys.exit(1)
