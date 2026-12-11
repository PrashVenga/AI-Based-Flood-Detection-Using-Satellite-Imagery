"""
U-Net Model Inference
Final Year Project
AI-Based Flood Detection Using Satellite Imagery
"""

import json
from pathlib import Path

import torch
import segmentation_models_pytorch as smp

import numpy as np
import rasterio
import time


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "unet_best.pth"
)

STATS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "preprocessing"
    / "normalisation_stats.json"
)

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------------------------

def load_trained_model():

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=2,
        classes=2,
        activation=None
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    epoch = checkpoint["epoch"]
    validation_dice = checkpoint["validation_dice"]

    if epoch != 9:
        raise ValueError("Unexpected checkpoint epoch.")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    return model, epoch, validation_dice


# ---------------------------------------------------------
# LOAD TRAINING NORMALISATION STATISTICS
# ---------------------------------------------------------

def load_normalisation_statistics():

    if not STATS_PATH.is_file():
        raise FileNotFoundError(STATS_PATH)

    with STATS_PATH.open("r", encoding="utf-8") as file:
        stats = json.load(file)

    return stats

# ---------------------------------------------------------
# SATELLITE IMAGE PROCESSING
# ---------------------------------------------------------

def load_satellite_image(image_path):

    with rasterio.open(image_path) as src:

        # Validate input dimensions and channels
        if src.count != 2:
            raise ValueError(
                "Input must contain exactly two bands (VV and VH)."
            )

        if src.width != 512 or src.height != 512:
            raise ValueError(
                "Input image must be 512 x 512 pixels."
            )

        image = src.read([1, 2]).astype(np.float32)

        profile = src.profile.copy()

        # Identify valid input pixels
        valid_mask = (
            np.all(src.read_masks([1, 2]) > 0, axis=0)
            & np.all(np.isfinite(image), axis=0)
        )

    if not np.any(valid_mask):
        raise ValueError("Image contains no valid pixels.")

    return image, profile, valid_mask


# ---------------------------------------------------------
# IMAGE NORMALISATION
# ---------------------------------------------------------

def normalise_image(image, stats, valid_mask):

    mean = np.array(
        [stats["VV_mean"], stats["VH_mean"]],
        dtype=np.float32
    ).reshape(2, 1, 1)

    std = np.array(
        [stats["VV_std"], stats["VH_std"]],
        dtype=np.float32
    ).reshape(2, 1, 1)

    normalised = (image - mean) / std

    normalised = np.nan_to_num(
        normalised,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Replace invalid input pixels with the training mean
    normalised[:, ~valid_mask] = 0.0

    tensor = torch.from_numpy(normalised).float()

    return tensor.unsqueeze(0)


# ---------------------------------------------------------
# WATER SEGMENTATION INFERENCE
# ---------------------------------------------------------

def predict_water(model, image_tensor, valid_mask):

    start_time = time.perf_counter()

    with torch.inference_mode():

        output = model(image_tensor.to(DEVICE))

        prediction = torch.argmax(
            output, dim=1
        ).squeeze(0).cpu().numpy()

    inference_time = time.perf_counter() - start_time

    prediction = prediction.astype(np.uint8)

    # Reserve 255 for invalid input pixels
    prediction[~valid_mask] = 255

    return prediction, inference_time


# ---------------------------------------------------------
# PREDICTED WATER COVERAGE
# ---------------------------------------------------------

def calculate_water_coverage(prediction):

    valid_pixels = int(np.count_nonzero(prediction != 255))

    water_pixels = int(np.count_nonzero(prediction == 1))

    non_water_pixels = int(np.count_nonzero(prediction == 0))

    water_percentage = (
        water_pixels / valid_pixels * 100
        if valid_pixels > 0 else 0.0
    )

    return {
        "valid_pixels": valid_pixels,
        "water_pixels": water_pixels,
        "non_water_pixels": non_water_pixels,
        "water_percentage": water_percentage
    }


# ---------------------------------------------------------
# COMPLETE INFERENCE PIPELINE
# ---------------------------------------------------------

def run_inference(image_path, model, stats):

    image, profile, valid_mask = load_satellite_image(
        image_path
    )

    image_tensor = normalise_image(
        image, stats, valid_mask
    )

    prediction, inference_time = predict_water(
        model, image_tensor, valid_mask
    )

    coverage = calculate_water_coverage(prediction)

    return {
        "image": image,
        "prediction": prediction,
        "profile": profile,
        "valid_mask": valid_mask,
        "coverage": coverage,
        "inference_time": inference_time
    }

    # ---------------------------------------------------------
# GEOTIFF SEGMENTATION EXPORT
# ---------------------------------------------------------

def export_segmentation(result):

    prediction = result["prediction"]
    source_profile = result["profile"]

    export_profile = {
        "driver": "GTiff",
        "height": prediction.shape[0],
        "width": prediction.shape[1],
        "count": 1,
        "dtype": "uint8",
        "crs": source_profile["crs"],
        "transform": source_profile["transform"],
        "nodata": 255,
        "compress": "lzw"
    }

    with rasterio.io.MemoryFile() as memfile:

        with memfile.open(**export_profile) as dst:

            dst.write(prediction, 1)

            dst.set_band_description(
                1, "Predicted Water Mask"
            )

            dst.update_tags(
                model="U-Net ResNet50",
                checkpoint_epoch="9",
                class_0="Non-water",
                class_1="Water",
                class_255="NoData"
            )

        return memfile.read()
        
# ---------------------------------------------------------
# MODEL INTEGRATION TEST
# ---------------------------------------------------------

def run_integration_test():

    print("=" * 55)
    print("U-NET MODEL INTEGRATION TEST")
    print("=" * 55)

    model, epoch, validation_dice = load_trained_model()

    stats = load_normalisation_statistics()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Architecture: U-Net")
    print("Encoder: ResNet50")
    print("Input channels: 2 (VV and VH)")
    print("Output classes: 2")
    print("Processing device:", DEVICE)
    print("Checkpoint epoch:", epoch)
    print(f"Validation Dice: {validation_dice:.4f}")
    print(f"Total parameters: {total_parameters:,}")

    print("\nTRAINING NORMALISATION STATISTICS")
    print("-" * 55)

    for key, value in stats.items():
        print(f"{key}: {value:.4f}")

    # Verify model input and output dimensions
    dummy_input = torch.zeros(1, 2, 512, 512)

    with torch.inference_mode():
        output = model(dummy_input)

    assert output.shape == (1, 2, 512, 512)

    print("\nMODEL COMPATIBILITY CHECK")
    print("-" * 55)

    print("Input shape:", list(dummy_input.shape))
    print("Output shape:", list(output.shape))
    print("Model loaded successfully: PASS")
    print("Normalisation statistics loaded: PASS")
    print("Forward pass: PASS")

    print("\nMODEL INTEGRATION STATUS: PASS")


if __name__ == "__main__":

    run_integration_test()