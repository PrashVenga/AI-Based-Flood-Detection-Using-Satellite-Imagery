from pathlib import Path

import numpy as np
import rasterio

from inference import (
    load_trained_model,
    load_normalisation_statistics,
    run_inference,
    export_segmentation
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

image_path = (
    PROJECT_ROOT
    / "sample_images"
    / "Paraguay_1029191_S1Hand.tif"
)

output_path = (
    PROJECT_ROOT
    / "outputs"
    / "prototype"
    / "predicted_water_mask.tif"
)

model, _, _ = load_trained_model()
stats = load_normalisation_statistics()

result = run_inference(image_path, model, stats)

# Export segmentation
output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_path.write_bytes(
    export_segmentation(result)
)

# Verify exported GeoTIFF
with rasterio.open(output_path) as src:

    mask = src.read(1)

    assert src.count == 1
    assert mask.shape == (512, 512)
    assert src.nodata == 255

    assert src.crs == result["profile"]["crs"]
    assert src.transform == result["profile"]["transform"]

    assert np.array_equal(
        mask, result["prediction"]
    )

    print("=" * 50)
    print("GEOTIFF EXPORT VERIFICATION")
    print("=" * 50)

    print("Output dimensions:", mask.shape)
    print("Number of bands:", src.count)
    print("Data type:", mask.dtype)
    print("Coordinate reference system:", src.crs)
    print("NoData value:", src.nodata)
    print("Unique pixel values:", np.unique(mask))

    print("Spatial reference preserved: PASS")
    print("Prediction integrity: PASS")

print("\nGEOTIFF EXPORT STATUS: PASS")
print("Saved to:", output_path)