# ================================================================
# TEMUCO FLOOD MAPPING
# FIGURE 8 - CORRELATION / ASSOCIATION MATRIX OF 15 FEATURES
#
# Numeric vs Numeric         : Spearman correlation
# Categorical vs Numeric     : Correlation Ratio (Eta)
# Categorical vs Categorical : Bias-corrected Cramer's V
#
# Outputs:
#   1. Figure8_Feature_Correlation_Matrix.png
#   2. Figure8_Feature_Correlation_Matrix.pdf
#   3. Figure8_Feature_Association_Matrix.csv
#   4. Figure8_Feature_Association_Methods.csv
#
# Corrections:
#   - Exact input raster filenames
#   - Raster alignment validation
#   - Common valid pixel mask across all 15 features
#   - Aspect = -1 excluded only from Aspect comparisons
#   - Safe saving if output files are locked
# ================================================================
from pathlib import Path
from datetime import datetime
import warnings
import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, chi2_contingency
warnings.filterwarnings("ignore")

# ------------------------------------------------
# 1. PATHS
# ------------------------------------------------
PROJECT = Path(r"F:\my map\flood temuco")
DATA_FOLDER = PROJECT / "data"
OUTPUT_FOLDER = PROJECT / "Figures"
OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)
# Number of randomly sampled grid pixels
SAMPLE_SIZE = 200_000
RANDOM_STATE = 42
# Minimum observations required for a pair
MINIMUM_SAMPLE_SIZE = 100

# ------------------------------------------------
# 2. FEATURES
# ------------------------------------------------
FEATURES = [
    "Aspect",
    "Average_precipitation",
    "DEM",
    "Depression_areas",
    "Distance_major_streams",
    "Distance_minor_streams",
    "Distance_waterbodies",
    "Distance_roads",
    "HAND",
    "LULC",
    "NDVI",
    "Slope",
    "Soil_hydrologic_group",
    "Soil_type",
    "TWI"
]

# Categorical variables
CATEGORICAL_FEATURES = [
    "LULC",
    "Soil_hydrologic_group",
    "Soil_type"
]

# Exact filenames confirmed in the data folder
RASTER_FILES = {
    "Aspect":
        "Temuco_Aspect.tif",
    "Average_precipitation":
        "Temuco_Average_precipitation.tif",
    "DEM":
        "Temuco_DEM.tif",
    "Depression_areas":
        "Temuco_Depression_areas.tif",
    "Distance_major_streams":
        "Temuco_Distance_major_streams.tif",
    "Distance_minor_streams":
        "Temuco_Distance_minor_streams.tif",
    "Distance_waterbodies":
        "Temuco_Distance_waterbodies.tif",
    "Distance_roads":
        "Temuco_Distance_roads.tif",
    "HAND":
        "Temuco_HAND.tif",
    "LULC":
        "Temuco_LULC.tif",
    "NDVI":
        "Temuco_NDVI.tif",
    "Slope":
        "Temuco_Slope.tif",
    "Soil_hydrologic_group":
        "Temuco_Soil_hydrologic_group.tif",
    "Soil_type":
        "Temuco_Soil_type.tif",
    "TWI":
        "Temuco_TWI.tif"
}

# ------------------------------------------------
# 3. SAFE OUTPUT FUNCTIONS
# ------------------------------------------------
def alternative_path(path):
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    return path.with_name(
        f"{path.stem}_{timestamp}{path.suffix}"
    )

def safe_save_csv(dataframe, path, **kwargs):
    try:
        dataframe.to_csv(
            path,
            **kwargs
        )
        print(f"[SAVED] {path.name}")
        return path
    except PermissionError:
        new_path = alternative_path(path)
        dataframe.to_csv(
            new_path,
            **kwargs
        )
        print(
            "[SAVED - ALTERNATIVE NAME] "
            f"{new_path.name}"
        )
        return new_path

def safe_save_figure(fig, path, **kwargs):
    try:
        fig.savefig(
            path,
            **kwargs
        )
        print(f"[SAVED] {path.name}")
        return path
    except PermissionError:
        new_path = alternative_path(path)
        fig.savefig(
            new_path,
            **kwargs
        )
        print(
            "[SAVED - ALTERNATIVE NAME] "
            f"{new_path.name}"
        )
        return new_path

# ------------------------------------------------
# 4. FIND INPUT RASTERS
# ------------------------------------------------
print("=" * 75)
print(
    "TEMUCO - FIGURE 8: FEATURE CORRELATION MATRIX"
)
print("=" * 75)

raster_paths = {
    feature: DATA_FOLDER / filename
    for feature, filename in RASTER_FILES.items()
}

print("\nINPUT RASTERS")
print("-" * 75)

missing = []
for feature in FEATURES:
    if raster_paths[feature].is_file():
        print(
            f"[FOUND] {feature}: "
            f"{raster_paths[feature]}"
        )
    else:
        print(
            f"[MISSING] {feature}: "
            f"{raster_paths[feature]}"
        )
        missing.append(feature)

if missing:
    raise FileNotFoundError(
        "Some input rasters were not found:\n"
        + "\n".join(missing)
    )
print("\nAll 15 raster files were found successfully.")

# ------------------------------------------------
# 5. CHECK RASTER GRID CONSISTENCY
# ------------------------------------------------
print("\nCHECKING RASTER ALIGNMENT")
print("-" * 75)
reference_profile = None
reference_name = None

for feature in FEATURES:
    with rasterio.open(
        raster_paths[feature]
    ) as src:
        current = {
            "width": src.width,
            "height": src.height,
            "crs": src.crs,
            "transform": src.transform,
            "count": src.count
        }
        if current["count"] < 1:
            raise ValueError(
                f"{feature} has no raster bands."
            )
        if reference_profile is None:
            reference_profile = current
            reference_name = feature
        else:
            checks = [
                current["width"]
                == reference_profile["width"],
                current["height"]
                == reference_profile["height"],
                current["crs"]
                == reference_profile["crs"],
                current["transform"]
                == reference_profile["transform"]
            ]
            if not all(checks):
                raise ValueError(
                    f"Raster grid mismatch: {feature}\n"
                    f"Reference raster: {reference_name}\n"
                    "Do not calculate correlations until "
                    "rasters are aligned to the same grid."
                )
        print(
            f"{feature:30s} "
            f"{src.width} x {src.height} | "
            f"{src.crs}"
        )

WIDTH = reference_profile["width"]
HEIGHT = reference_profile["height"]
TOTAL_PIXELS = WIDTH * HEIGHT

print("\nReference dimensions:", WIDTH, "x", HEIGHT)
print("Total pixels:", f"{TOTAL_PIXELS:,}")

# ------------------------------------------------
# 6. RANDOM PIXEL SAMPLING AND COMMON VALID MASK
# ------------------------------------------------
print("\nSAMPLING COMMON VALID PIXELS")
print("-" * 75)

rng = np.random.default_rng(
    RANDOM_STATE
)

sample_count = min(
    SAMPLE_SIZE,
    TOTAL_PIXELS
)

# Random sample from the complete raster grid
sample_indices = rng.choice(
    TOTAL_PIXELS,
    size=sample_count,
    replace=False
)

sampled_data = {}
common_valid = np.ones(
    sample_count,
    dtype=bool
)

individual_valid_counts = {}

for feature in FEATURES:
    path = raster_paths[feature]
    with rasterio.open(path) as src:
        array = src.read(1).astype(
            np.float64
        )
        # Raster values at sampled positions
        values = array.ravel()[
            sample_indices
        ]
        # Validity mask from raster metadata
        raster_mask = (
            src.read_masks(1)
            .ravel()[sample_indices] > 0
        )
        valid = (
            raster_mask
            & np.isfinite(values)
        )
        # Handle NoData values
        if src.nodata is not None:
            if np.isnan(src.nodata):
                valid &= ~np.isnan(values)
            else:
                valid &= (
                    values != src.nodata
                )
        # Save individual valid count
        individual_valid_counts[feature] = int(
            valid.sum()
        )
        # Common validity across all 15 features
        common_valid &= valid
        sampled_data[feature] = values
        print(
            f"{feature:30s} "
            f"individual valid sampled values: "
            f"{valid.sum():,}"
        )

# ------------------------------------------------
# APPLY COMMON MASK
# ------------------------------------------------
df = pd.DataFrame({
    feature: sampled_data[feature][common_valid]
    for feature in FEATURES
})

# Remove non-finite values
df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)
df.dropna(
    inplace=True
)
df.reset_index(
    drop=True,
    inplace=True
)

if len(df) < MINIMUM_SAMPLE_SIZE:
    raise ValueError(
        "Too few common valid pixels. "
        "Check raster NoData values and spatial overlap."
    )

print("\nFINAL SAMPLE")
print("-" * 75)
print(
    "Candidate sampled grid pixels:",
    f"{sample_count:,}"
)
print(
    "Valid common pixels:",
    f"{len(df):,}"
)
print(
    "Number of features:",
    len(FEATURES)
)
print(
    "Random seed:",
    RANDOM_STATE
)

# ------------------------------------------------
# ASPECT VALIDITY
# ------------------------------------------------
# Aspect value -1 represents flat terrain.
# It is excluded only from comparisons involving Aspect.
aspect_valid = (
    np.isfinite(
        df["Aspect"].to_numpy()
    )
    & (df["Aspect"].to_numpy() >= 0)
    & (df["Aspect"].to_numpy() < 360)
)

print(
    "\nValid directional Aspect observations:",
    f"{aspect_valid.sum():,}"
)
print(
    "Aspect = -1 or invalid values excluded:",
    f"{(~aspect_valid).sum():,}"
)

# ------------------------------------------------
# 7. STATISTICAL ASSOCIATION FUNCTIONS
# ------------------------------------------------
def cramers_v(x, y):
    """
    Bias-corrected Cramer's V
    for categorical-categorical association.
    """
    table = pd.crosstab(
        x,
        y
    )
    if min(table.shape) < 2:
        return np.nan
    n = table.to_numpy().sum()
    if n <= 1:
        return np.nan
    chi2 = chi2_contingency(
        table,
        correction=False
    )[0]
    phi2 = chi2 / n
    r, k = table.shape
    # Bias correction
    phi2_corrected = max(
        0,
        phi2 - (
            (k - 1) * (r - 1)
        ) / (n - 1)
    )
    r_corrected = (
        r - ((r - 1) ** 2) / (n - 1)
    )
    k_corrected = (
        k - ((k - 1) ** 2) / (n - 1)
    )
    denominator = min(
        k_corrected - 1,
        r_corrected - 1
    )
    if denominator <= 0:
        return np.nan
    return float(
        np.sqrt(
            phi2_corrected / denominator
        )
    )

def correlation_ratio(categories, measurements):
    """
    Correlation ratio (Eta)
    for categorical-numeric association.
    """
    categories = np.asarray(
        categories
    )
    measurements = np.asarray(
        measurements,
        dtype=float
    )
    valid = (
        pd.notna(categories)
        & np.isfinite(measurements)
    )
    categories = categories[valid]
    measurements = measurements[valid]
    if len(measurements) < 2:
        return np.nan
    overall_mean = np.mean(
        measurements
    )
    total_ss = np.sum(
        (
            measurements - overall_mean
        ) ** 2
    )
    if total_ss == 0:
        return np.nan
    between_ss = 0.0
    for category in np.unique(categories):
        group = measurements[
            categories == category
        ]
        if len(group) > 0:
            between_ss += (
                len(group)
                * (
                    np.mean(group)
                    - overall_mean
                ) ** 2
            )
    eta_squared = (
        between_ss / total_ss
    )
    return float(
        np.sqrt(
            np.clip(eta_squared, 0, 1)
        )
    )

# ------------------------------------------------
# 8. CALCULATE MIXED ASSOCIATION MATRIX
# ------------------------------------------------
print("\nCALCULATING ASSOCIATION MATRIX")
print("-" * 75)

matrix = pd.DataFrame(
    np.eye(len(FEATURES)),
    index=FEATURES,
    columns=FEATURES
)

methods = pd.DataFrame(
    "",
    index=FEATURES,
    columns=FEATURES
)

sample_sizes = pd.DataFrame(
    0,
    index=FEATURES,
    columns=FEATURES,
    dtype=int
)

# Calculate pairwise associations
for i, feature1 in enumerate(FEATURES):
    for j in range(i + 1, len(FEATURES)):
        feature2 = FEATURES[j]
        cat1 = (
            feature1 in CATEGORICAL_FEATURES
        )
        cat2 = (
            feature2 in CATEGORICAL_FEATURES
        )
        x_all = df[feature1].to_numpy()
        y_all = df[feature2].to_numpy()

        # Use common valid sample.
        # Exclude Aspect = -1 only when Aspect is involved.
        if feature1 == "Aspect":
            pair_valid = aspect_valid.copy()
        elif feature2 == "Aspect":
            pair_valid = aspect_valid.copy()
        else:
            pair_valid = np.ones(
                len(df),
                dtype=bool
            )

        pair_valid &= np.isfinite(x_all)
        pair_valid &= np.isfinite(y_all)

        x = x_all[pair_valid]
        y = y_all[pair_valid]

        n = len(x)

        if n < MINIMUM_SAMPLE_SIZE:
            value = np.nan
            method = "Insufficient observations"

        elif not cat1 and not cat2:
            # Numeric-numeric: Spearman
            value = spearmanr(
                x,
                y
            ).statistic
            method = "Spearman"

        elif cat1 and cat2:
            # Categorical-categorical: Cramer's V
            value = cramers_v(
                x,
                y
            )
            method = "Cramer's V"

        else:
            # Categorical-numeric: Eta
            if cat1:
                value = correlation_ratio(
                    x,
                    y
                )
            else:
                value = correlation_ratio(
                    y,
                    x
                )
            method = "Correlation Ratio (Eta)"

        # Store symmetric matrix values
        matrix.loc[
            feature1,
            feature2
        ] = value
        matrix.loc[
            feature2,
            feature1
        ] = value

        methods.loc[
            feature1,
            feature2
        ] = method
        methods.loc[
            feature2,
            feature1
        ] = method

        sample_sizes.loc[
            feature1,
            feature2
        ] = n
        sample_sizes.loc[
            feature2,
            feature1
        ] = n

        if np.isfinite(value):
            value_text = f"{value:.4f}"
        else:
            value_text = "NaN"

        print(
            f"{feature1:28s} | "
            f"{feature2:28s} | "
            f"{method:28s} | "
            f"{value_text:>8s} | "
            f"n={n:,}"
        )

# ------------------------------------------------
# 9. SAVE CSV FILES
# ------------------------------------------------
print("\nSAVING CSV FILES")
print("-" * 75)

matrix_path = (
    OUTPUT_FOLDER /
    "Figure8_Feature_Association_Matrix.csv"
)

methods_path = (
    OUTPUT_FOLDER /
    "Figure8_Feature_Association_Methods.csv"
)

matrix_path = safe_save_csv(
    matrix,
    matrix_path,
    encoding="utf-8-sig",
    float_format="%.5f"
)

methods_path = safe_save_csv(
    methods,
    methods_path,
    encoding="utf-8-sig"
)

# ------------------------------------------------
# 10. CREATE SCIENTIFIC HEATMAP
# ------------------------------------------------
print("\nCREATING FIGURE 8")
print("-" * 75)

sns.set_theme(
    style="white",
    font_scale=0.85
)

fig, ax = plt.subplots(
    figsize=(17, 14),
    dpi=300
)

sns.heatmap(
    matrix,
    ax=ax,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={
        "size": 8
    },
    square=True,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label": "Association coefficient",
        "shrink": 0.80
    }
)

ax.set_title(
    "Figure 8. Correlation Matrix of Features",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    fontsize=9
)

ax.set_yticklabels(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=9
)

ax.set_xlabel("")
ax.set_ylabel("")

plt.tight_layout()

png_path = (
    OUTPUT_FOLDER /
    "Figure8_Feature_Correlation_Matrix.png"
)

pdf_path = (
    OUTPUT_FOLDER /
    "Figure8_Feature_Correlation_Matrix.pdf"
)

png_path = safe_save_figure(
    fig,
    png_path,
    dpi=600,
    bbox_inches="tight"
)

pdf_path = safe_save_figure(
    fig,
    pdf_path,
    bbox_inches="tight"
)

plt.close(fig)

# ------------------------------------------------
# 11. SUMMARY
# ------------------------------------------------
print("\n" + "=" * 75)
print("FIGURE 8 PROCESSING FINISHED")
print("=" * 75)

print(
    "Output folder:",
    OUTPUT_FOLDER
)

print("\nGenerated files:")

output_files = [
    png_path,
    pdf_path,
    matrix_path,
    methods_path
]

all_files_exist = True

for path in output_files:
    if path.exists():
        print(
            f"[OK] {path.name} | "
            f"{path.stat().st_size / 1024:.2f} KB"
        )
    else:
        all_files_exist = False
        print(
            f"[MISSING] {path.name}"
        )

print("\nSample information:")
print(
    "Candidate sampled pixels:",
    f"{sample_count:,}"
)
print(
    "Final common valid sample:",
    f"{len(df):,}"
)
print(
    "Number of features:",
    len(FEATURES)
)
print(
    "Random seed:",
    RANDOM_STATE
)

print("\nIndividual valid sampled pixels:")
for feature in FEATURES:
    print(
        f"{feature:30s} "
        f"{individual_valid_counts[feature]:,}"
    )

print("\nIMPORTANT:")
print(
    "All feature pairs use the same common valid spatial sample."
)
print(
    "Aspect = -1 is excluded only from Aspect comparisons."
)
print(
    "Spearman values are signed (-1 to +1)."
)
print(
    "Cramer's V and Eta values are unsigned (0 to 1)."
)
print(
    "The heatmap color scale is retained from the original script."
)
print(
    "Categorical association coefficients must not be interpreted "
    "as positive or negative."
)
print(
    "Spearman correlation for Aspect does not fully account "
    "for its circular nature."
)

print("\n" + "-" * 75)

if all_files_exist:
    print(
        "SUCCESS: All four output files were created."
    )
else:
    print(
        "WARNING: One or more output files are missing."
    )

print("\nAll tasks finished.")
