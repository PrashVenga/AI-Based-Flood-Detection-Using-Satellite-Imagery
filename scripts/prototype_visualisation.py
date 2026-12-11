"""
Prototype Segmentation Visualisation
AI-Based Flood Detection Using Satellite Imagery
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from inference import (
    load_trained_model,
    load_normalisation_statistics,
    run_inference
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "prototype"


# ---------------------------------------------------------
# PREPARE SATELLITE IMAGE FOR DISPLAY
# ---------------------------------------------------------

def prepare_display_image(image, valid_mask):

    vv = image[0].copy()

    valid_values = vv[valid_mask]

    vmin, vmax = np.percentile(
        valid_values, [2, 98]
    )

    if vmax <= vmin:
        vmax = vmin + 1

    display = np.clip(
        (vv - vmin) / (vmax - vmin),
        0, 1
    )

    display[~valid_mask] = 0

    return display


# ---------------------------------------------------------
# CREATE SEGMENTATION VISUALS
# ---------------------------------------------------------

def create_visualisations(result):

    prediction = result["prediction"]

    original = prepare_display_image(
        result["image"],
        result["valid_mask"]
    )

    # Convert grayscale image to RGB
    overlay = np.stack(
        [original, original, original],
        axis=-1
    )

    # Blue water highlight
    water_colour = np.array([0.0, 0.55, 1.0])

    water_pixels = prediction == 1

    alpha = 0.65

    overlay[water_pixels] = (
        (1 - alpha) * overlay[water_pixels]
        + alpha * water_colour
    )

    # Display mask:
    # 0 = non-water
    # 1 = water
    # 2 = invalid

    display_mask = prediction.copy()
    display_mask[display_mask == 255] = 2

    return original, display_mask, overlay


# ---------------------------------------------------------
# SAVE VISUALISATIONS
# ---------------------------------------------------------

def save_visualisations(result):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    original, mask, overlay = (
        create_visualisations(result)
    )

    mask_cmap = ListedColormap([
        "#FFFFFF",
        "#1565C0",
        "#BDBDBD"
    ])

    # Save individual images
    plt.imsave(
        OUTPUT_DIR / "sentinel1_input.png",
        original,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    plt.imsave(
        OUTPUT_DIR / "predicted_water_mask.png",
        mask,
        cmap=mask_cmap,
        vmin=0,
        vmax=2
    )

    plt.imsave(
        OUTPUT_DIR / "segmentation_overlay.png",
        overlay
    )

    # Combined visualisation
    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(
        original,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0].set_title("Sentinel-1 VV Imagery")

    axes[1].imshow(
        mask,
        cmap=mask_cmap,
        vmin=0,
        vmax=2
    )

    axes[1].set_title("Predicted Water Mask")

    axes[2].imshow(overlay)

    axes[2].set_title("Segmentation Overlay")

    for ax in axes:
        ax.axis("off")

    coverage = result["coverage"]["water_percentage"]

    fig.suptitle(
        f"U-Net Water Segmentation | "
        f"Predicted Coverage: {coverage:.2f}%",
        fontsize=16,
        fontweight="bold"
    )

    legend = [
        Patch(
            facecolor="#1565C0",
            label="Predicted Water"
        ),
        Patch(
            facecolor="#FFFFFF",
            edgecolor="black",
            label="Non-water"
        ),
        Patch(
            facecolor="#BDBDBD",
            label="Invalid"
        )
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=3
    )

    plt.tight_layout(
        rect=[0, 0.08, 1, 0.92]
    )

    plt.savefig(
        OUTPUT_DIR / "prototype_segmentation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("\nVISUALISATION STATUS: PASS")
    print("Outputs saved to:", OUTPUT_DIR)


# ---------------------------------------------------------
# VISUALISATION TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    model, _, _ = load_trained_model()

    stats = load_normalisation_statistics()

    image_path = (
        PROJECT_ROOT
        / "sample_images"
        / "Paraguay_1029191_S1Hand.tif"
    )

    result = run_inference(
        image_path,
        model,
        stats
    )

    save_visualisations(result)