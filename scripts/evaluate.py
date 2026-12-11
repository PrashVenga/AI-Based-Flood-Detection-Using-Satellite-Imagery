
"""
Model Evaluation Script
Final Year Project
AI-Based Flood Detection Using Satellite Imagery

Evaluates FCN, U-Net and DeepLabV3 using the
official Sen1Floods11 test dataset.
"""

import csv
from pathlib import Path

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from torchvision.models.segmentation import (
    fcn_resnet50,
    deeplabv3_resnet50
)

from preprocessing import create_dataloaders


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = (
    PROJECT_ROOT / "dataset" / "Sen1Floods11" / "checkpoints"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = OUTPUT_DIR / "model_comparison.csv"


# ---------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------

MODEL_CONFIGS = [
    ("FCN", "fcn_best.pth", 8),
    ("U-Net", "unet_best.pth", 9),
    ("DeepLabV3", "deeplabv3_best.pth", 10)
]


# ---------------------------------------------------------
# RECONSTRUCT MODEL ARCHITECTURES
# ---------------------------------------------------------

def create_model(model_name):

    if model_name == "U-Net":

        return smp.Unet(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=2,
            classes=2,
            activation=None
        )

    elif model_name == "FCN":

        model = fcn_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=2,
            aux_loss=False
        )

    elif model_name == "DeepLabV3":

        model = deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=2,
            aux_loss=False
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Adapt input layer for Sentinel-1 VV and VH
    old_conv = model.backbone.conv1

    model.backbone.conv1 = nn.Conv2d(
        in_channels=2,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )

    return model


# ---------------------------------------------------------
# LOAD TRAINED CHECKPOINT
# ---------------------------------------------------------

def load_model(
    model_name,
    checkpoint_name,
    expected_epoch,
    device
):

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    model = create_model(model_name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    selected_epoch = checkpoint["epoch"]
    validation_dice = checkpoint["validation_dice"]

    if selected_epoch != expected_epoch:
        raise ValueError(
            f"{model_name}: unexpected checkpoint epoch "
            f"{selected_epoch}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    del checkpoint

    model = model.to(device)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Selected epoch:", selected_epoch)
    print(f"Validation Dice: {validation_dice:.4f}")

    return model, selected_epoch, validation_dice


# ---------------------------------------------------------
# TEST-SET EVALUATION
# ---------------------------------------------------------

def evaluate_model(model, model_name, test_loader, device):

    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    total_loss = 0.0
    batches_processed = 0
    samples_processed = 0

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    with torch.inference_mode():

        for batch_index, batch in enumerate(test_loader):

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            outputs = model(images)

            if isinstance(outputs, dict):
                outputs = outputs["out"]

            predictions = torch.argmax(outputs, dim=1)

            valid = masks != -1

            samples_processed += images.shape[0]

            if valid.any():

                loss = criterion(outputs, masks)

                total_loss += loss.item()
                batches_processed += 1

                predictions = predictions[valid]
                targets = masks[valid]

                pred_water = predictions == 1
                true_water = targets == 1

                tp += (pred_water & true_water).sum().item()
                tn += (~pred_water & ~true_water).sum().item()
                fp += (pred_water & ~true_water).sum().item()
                fn += (~pred_water & true_water).sum().item()

            if (
                batch_index == 0
                or (batch_index + 1) % 5 == 0
            ):
                print(
                    f"Test batch {batch_index + 1}/"
                    f"{len(test_loader)}"
                )

    assert samples_processed == len(test_loader.dataset)
    assert batches_processed > 0

    epsilon = 1e-8

    iou = tp / (tp + fp + fn + epsilon)

    dice = (2 * tp) / (2 * tp + fp + fn + epsilon)

    precision = tp / (tp + fp + epsilon)

    recall = tp / (tp + fn + epsilon)

    accuracy = (tp + tn) / (tp + tn + fp + fn + epsilon)

    return {
        "model": model_name,
        "test_samples": samples_processed,
        "test_loss": total_loss / batches_processed,
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn
    }


# ---------------------------------------------------------
# SAVE COMPARATIVE RESULTS
# ---------------------------------------------------------

def save_results(results):

    with RESULTS_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)


# ---------------------------------------------------------
# MAIN EVALUATION FUNCTION
# ---------------------------------------------------------

def main():

    print("=" * 60)
    print("INDEPENDENT TEST-SET MODEL EVALUATION")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_loader, valid_loader, test_loader, stats = (
        create_dataloaders(
            batch_size=2,
            num_workers=0
        )
    )

    # Verify dataset separation
    train_ids = {
        s["chip_id"] for s in train_loader.dataset.samples
    }

    valid_ids = {
        s["chip_id"] for s in valid_loader.dataset.samples
    }

    test_ids = {
        s["chip_id"] for s in test_loader.dataset.samples
    }

    assert len(test_loader.dataset) == 90
    assert len(test_ids) == 90
    assert train_ids.isdisjoint(test_ids)
    assert valid_ids.isdisjoint(test_ids)

    print("\nTest-set separation: PASS")
    print("Test samples:", len(test_loader.dataset))

    results = []

    for model_name, checkpoint_name, expected_epoch in MODEL_CONFIGS:

        print("\n" + "=" * 60)
        print(f"EVALUATING {model_name}")
        print("=" * 60)

        model, epoch, validation_dice = load_model(
            model_name,
            checkpoint_name,
            expected_epoch,
            device
        )

        result = evaluate_model(
            model,
            model_name,
            test_loader,
            device
        )

        result["selected_epoch"] = epoch
        result["validation_dice"] = validation_dice

        result["total_parameters"] = sum(
            p.numel() for p in model.parameters()
        )

        results.append(result)

        print(f"\nTest Loss:      {result['test_loss']:.4f}")
        print(f"Water IoU:      {result['iou']:.4f}")
        print(f"Dice Score:     {result['dice']:.4f}")
        print(f"Precision:      {result['precision']:.4f}")
        print(f"Recall:         {result['recall']:.4f}")
        print(f"Pixel Accuracy: {result['accuracy']:.4f}")

        # Save results after each model
        save_results(results)

        # Release memory before evaluating the next model
        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("ALL MODEL EVALUATIONS COMPLETE")
    print("=" * 60)

    print("Results saved to:")
    print(RESULTS_PATH)


if __name__ == "__main__":
    main()
