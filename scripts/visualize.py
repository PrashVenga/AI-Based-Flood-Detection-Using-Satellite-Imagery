import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio


# ---------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

hand_labeled_dir = (
    project_root
    / "dataset"
    / "Sen1Floods11"
    / "data"
    / "flood_events"
    / "HandLabeled"
)

s1_dir = hand_labeled_dir / "S1Hand"
label_dir = hand_labeled_dir / "LabelHand"
jrc_dir = hand_labeled_dir / "JRCWaterHand"

output_dir = project_root / "outputs" / "dataset_validation"
output_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# SELECT ONE SENTINEL-1 SAMPLE
# ---------------------------------------------------------

s1_files = sorted(s1_dir.glob("*.tif"))

if not s1_files:
    raise FileNotFoundError(
        f"No Sentinel-1 TIFF files found in:\n{s1_dir}"
    )

# Use the first available sample
s1_path = s1_files[0]

# Example:
# Bolivia_23014_S1Hand.tif
# becomes:
# Bolivia_23014
chip_id = s1_path.stem.replace("_S1Hand", "")


# ---------------------------------------------------------
# FIND MATCHING LABEL AND JRC MASK
# ---------------------------------------------------------

label_matches = list(
    label_dir.glob(f"{chip_id}*LabelHand.tif")
)

jrc_matches = list(
    jrc_dir.glob(f"{chip_id}*JRCWaterHand.tif")
)


if not label_matches:
    raise FileNotFoundError(
        f"No matching LabelHand file found for {chip_id}"
    )

if not jrc_matches:
    raise FileNotFoundError(
        f"No matching JRCWaterHand file found for {chip_id}"
    )


label_path = label_matches[0]
jrc_path = jrc_matches[0]


# ---------------------------------------------------------
# READ SENTINEL-1 IMAGE
# ---------------------------------------------------------

with rasterio.open(s1_path) as src:

    s1 = src.read().astype(np.float32)

    print("=" * 60)
    print("SENTINEL-1 SAMPLE")
    print("=" * 60)

    print("File:", s1_path.name)
    print("Shape:", s1.shape)
    print("Bands:", src.count)
    print("Data type:", src.dtypes)
    print("CRS:", src.crs)


# Sen1Floods11 band order:
# Band 1 = VV
# Band 2 = VH

vv = s1[0]
vh = s1[1]


# ---------------------------------------------------------
# READ HAND-LABELLED MASK
# ---------------------------------------------------------

with rasterio.open(label_path) as src:

    label = src.read(1)

    print("\nGround-truth mask:", label_path.name)
    print(
        "Mask values:",
        np.unique(label)
    )


# ---------------------------------------------------------
# READ JRC PERMANENT-WATER MASK
# ---------------------------------------------------------

with rasterio.open(jrc_path) as src:

    jrc = src.read(1)

    print("\nJRC permanent-water mask:", jrc_path.name)
    print(
        "JRC values:",
        np.unique(jrc)
    )


# ---------------------------------------------------------
# DISPLAY RANGE FOR SAR IMAGERY
# ---------------------------------------------------------

def get_display_limits(image):

    valid = image[np.isfinite(image)]

    if valid.size == 0:
        return 0, 1

    lower = np.percentile(valid, 2)
    upper = np.percentile(valid, 98)

    return lower, upper


vv_min, vv_max = get_display_limits(vv)
vh_min, vh_max = get_display_limits(vh)


# ---------------------------------------------------------
# VISUALISE SAMPLE
# ---------------------------------------------------------

fig, axes = plt.subplots(
    1,
    4,
    figsize=(16, 5)
)


# VV
axes[0].imshow(
    vv,
    cmap="gray",
    vmin=vv_min,
    vmax=vv_max
)

axes[0].set_title(
    "Sentinel-1 VV"
)

axes[0].axis("off")


# VH
axes[1].imshow(
    vh,
    cmap="gray",
    vmin=vh_min,
    vmax=vh_max
)

axes[1].set_title(
    "Sentinel-1 VH"
)

axes[1].axis("off")


# Hand-labelled mask
axes[2].imshow(
    label,
    cmap="viridis",
    vmin=-1,
    vmax=1
)

axes[2].set_title(
    "Ground-Truth Water Mask"
)

axes[2].axis("off")


# JRC permanent-water mask
axes[3].imshow(
    jrc,
    cmap="Blues"
)

axes[3].set_title(
    "JRC Permanent-Water Mask"
)

axes[3].axis("off")


fig.suptitle(
    f"Sen1Floods11 Sample: {chip_id}",
    fontsize=14
)

plt.tight_layout()


# ---------------------------------------------------------
# SAVE FIGURE
# ---------------------------------------------------------

output_path = (
    output_dir
    / f"{chip_id}_dataset_visualisation.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print(
    f"\nVisualisation saved to:\n{output_path}"
)


plt.show()