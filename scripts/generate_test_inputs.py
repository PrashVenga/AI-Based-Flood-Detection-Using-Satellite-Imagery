"""
Invalid Input Generation for System Testing
FloodScope AI - Final Year Project
"""

from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_IMAGE = (
    PROJECT_ROOT
    / "sample_images"
    / "Paraguay_1029191_S1Hand.tif"
)

TEST_DIR = PROJECT_ROOT / "test_inputs"

TEST_DIR.mkdir(parents=True, exist_ok=True)


# Load original satellite imagery

with rasterio.open(SOURCE_IMAGE) as src:

    image = src.read()
    profile = src.profile.copy()


# ---------------------------------------------------------
# T09: UNSUPPORTED FILE FORMAT
# ---------------------------------------------------------

plt.imsave(
    TEST_DIR / "T09_unsupported_format.png",
    image[0],
    cmap="gray"
)


# ---------------------------------------------------------
# T10: INCORRECT IMAGE DIMENSIONS
# ---------------------------------------------------------

small_profile = profile.copy()

small_profile.update(
    width=256,
    height=256
)

with rasterio.open(
    TEST_DIR / "T10_incorrect_dimensions.tif",
    "w",
    **small_profile
) as dst:

    dst.write(image[:, :256, :256])


# ---------------------------------------------------------
# T11: INCORRECT NUMBER OF BANDS
# ---------------------------------------------------------

single_band_profile = profile.copy()

single_band_profile.update(count=1)

with rasterio.open(
    TEST_DIR / "T11_single_band.tif",
    "w",
    **single_band_profile
) as dst:

    dst.write(image[0], 1)


# ---------------------------------------------------------
# T12: CORRUPTED GEOTIFF
# ---------------------------------------------------------

(TEST_DIR / "T12_corrupted_file.tif").write_bytes(
    b"This is not a valid GeoTIFF file."
)


# ---------------------------------------------------------
# T16: MISSING COORDINATE REFERENCE SYSTEM
# ---------------------------------------------------------

missing_crs_profile = profile.copy()

missing_crs_profile.update(crs=None)

with rasterio.open(
    TEST_DIR / "T16_missing_crs.tif",
    "w",
    **missing_crs_profile
) as dst:

    dst.write(image)


# ---------------------------------------------------------
# T17: NO VALID INPUT PIXELS
# ---------------------------------------------------------

invalid_profile = profile.copy()

invalid_profile.update(
    dtype="float32",
    nodata=-9999.0
)

invalid_image = np.full(
    (2, 512, 512),
    -9999.0,
    dtype=np.float32
)

with rasterio.open(
    TEST_DIR / "T17_all_nodata.tif",
    "w",
    **invalid_profile
) as dst:

    dst.write(invalid_image)


# ---------------------------------------------------------
# VERIFICATION
# ---------------------------------------------------------

print("=" * 55)
print("SYSTEM TEST INPUT GENERATION")
print("=" * 55)

for file in sorted(TEST_DIR.iterdir()):

    print(
        f"{file.name} | "
        f"{file.stat().st_size / 1024:.2f} KB"
    )

print("\nTEST INPUT GENERATION: COMPLETE")
print("Saved to:", TEST_DIR)