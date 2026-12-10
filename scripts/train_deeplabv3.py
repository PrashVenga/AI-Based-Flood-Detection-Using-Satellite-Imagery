"""
DeepLabV3 Training Script
Final Year Project
AI-Based Flood Detection Using Satellite Imagery

Current stage:
- DeepLabV3-ResNet50 baseline
- Sentinel-1 VV + VH input
- 2 segmentation classes:
    0 = non-water
    1 = water
- -1 pixels ignored during loss and metrics
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

from preprocessing import create_dataloaders

print("train_deeplabv3.py has started")

# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training" / "deeplabv3"
CHECKPOINT_DIR = PROJECT_ROOT / "dataset" / "Sen1Floods11" / "checkpoints"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "deeplabv3_best.pth"
HISTORY_PATH = OUTPUT_DIR / "deeplabv3_training_history.csv"


# ---------------------------------------------------------
# CREATE DeepLabV3 MODEL
# ---------------------------------------------------------

def create_deeplabv3_model():
    """
    Creates an DeepLabV3-ResNet50 segmentation model.

    The ResNet-50 backbone uses ImageNet pretrained weights.
    The first convolution is changed from 3 channels (RGB)
    to 2 channels for Sentinel-1 VV and VH.
    """

    print("\nCreating DeepLabV3-ResNet50 model...")

    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=2,
        aux_loss=False
    )

    # Original ResNet input layer expects RGB (3 channels)
    old_conv = model.backbone.conv1

    # New layer accepts Sentinel-1 VV + VH (2 channels)
    new_conv = nn.Conv2d(
        in_channels=2,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False
    )

    # Adapt pretrained RGB weights to two SAR channels
    with torch.no_grad():

        mean_weights = old_conv.weight.mean(
            dim=1,
            keepdim=True
        )

        new_conv.weight.copy_(
            mean_weights.repeat(1, 2, 1, 1)
        )

    model.backbone.conv1 = new_conv

    return model


# ---------------------------------------------------------
# SEGMENTATION METRICS
# ---------------------------------------------------------

def calculate_metrics(predictions, targets):
    """
    Calculates IoU, Dice, precision and recall
    for the WATER class (class 1).

    Pixels labelled -1 are ignored.
    """

    valid = targets != -1

    predictions = predictions[valid]
    targets = targets[valid]

    pred_water = predictions == 1
    true_water = targets == 1

    true_positive = (
        pred_water & true_water
    ).sum().item()

    false_positive = (
        pred_water & ~true_water
    ).sum().item()

    false_negative = (
        ~pred_water & true_water
    ).sum().item()

    epsilon = 1e-8

    iou = (
        true_positive
        / (
            true_positive
            + false_positive
            + false_negative
            + epsilon
        )
    )

    dice = (
        2 * true_positive
        / (
            2 * true_positive
            + false_positive
            + false_negative
            + epsilon
        )
    )

    precision = (
        true_positive
        / (
            true_positive
            + false_positive
            + epsilon
        )
    )

    recall = (
        true_positive
        / (
            true_positive
            + false_negative
            + epsilon
        )
    )

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


# ---------------------------------------------------------
# TRAIN ONE EPOCH
# ---------------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    max_batches=None
):

    model.train()

    total_loss = 0.0
    batches_processed = 0

    for batch_index, batch in enumerate(loader):

        if (
            max_batches is not None
            and batch_index >= max_batches
        ):
            break

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()

        output = model(images)["out"]

        loss = criterion(
            output,
            masks
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        batches_processed += 1

        if (
            (batch_index + 1) % 10 == 0
            or batch_index == 0
        ):

            print(
                f"  Training batch "
                f"{batch_index + 1}/{len(loader)} "
                f"- Loss: {loss.item():.4f}"
            )

    return (
        total_loss
        / max(batches_processed, 1)
    )


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def validate(
    model,
    loader,
    criterion,
    device,
    max_batches=None
):

    model.eval()

    total_loss = 0.0
    batches_processed = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    with torch.no_grad():

        for batch_index, batch in enumerate(loader):

            if (
                max_batches is not None
                and batch_index >= max_batches
            ):
                break

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            output = model(images)["out"]

            loss = criterion(
                output,
                masks
            )

            total_loss += loss.item()
            batches_processed += 1

            predictions = torch.argmax(
                output,
                dim=1
            )

            valid = masks != -1

            predictions = predictions[valid]
            targets = masks[valid]

            pred_water = predictions == 1
            true_water = targets == 1

            total_tp += (
                pred_water & true_water
            ).sum().item()

            total_fp += (
                pred_water & ~true_water
            ).sum().item()

            total_fn += (
                ~pred_water & true_water
            ).sum().item()

    epsilon = 1e-8

    iou = (
        total_tp
        / (
            total_tp
            + total_fp
            + total_fn
            + epsilon
        )
    )

    dice = (
        2 * total_tp
        / (
            2 * total_tp
            + total_fp
            + total_fn
            + epsilon
        )
    )

    precision = (
        total_tp
        / (
            total_tp
            + total_fp
            + epsilon
        )
    )

    recall = (
        total_tp
        / (
            total_tp
            + total_fn
            + epsilon
        )
    )

    average_loss = (
        total_loss
        / max(batches_processed, 1)
    )

    return {
        "loss": average_loss,
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall
    }


# ---------------------------------------------------------
# SAVE HISTORY
# ---------------------------------------------------------

def save_history(history):

    with HISTORY_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "validation_loss",
                "iou",
                "dice",
                "precision",
                "recall"
            ]
        )

        writer.writeheader()

        writer.writerows(history)


# ---------------------------------------------------------
# MAIN TRAINING FUNCTION
# ---------------------------------------------------------

def train_model(
    epochs=10,
    batch_size=2,
    learning_rate=1e-4,
    max_train_batches=None,
    max_val_batches=None
):

    print("=" * 60)
    print("DEEPLABV3-RESNET50 FLOOD SEGMENTATION TRAINING")
    print("=" * 60)

    # -----------------------------------------------------
    # DEVICE
    # -----------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"\nDevice: {device}"
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        print(
            "WARNING: CUDA GPU not detected."
        )

        print(
            "Use this machine for the smoke test only "
            "if training is too slow."
        )


    # -----------------------------------------------------
    # DATA
    # -----------------------------------------------------

    (
        train_loader,
        valid_loader,
        _,
        _
    ) = create_dataloaders(
        batch_size=batch_size,
        num_workers=0
    )


    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = create_deeplabv3_model()

    model = model.to(device)


    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------

    # -1 pixels are ignored
    criterion = nn.CrossEntropyLoss(
        ignore_index=-1
    )


    # -----------------------------------------------------
    # OPTIMISER
    # -----------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )


    print(
        f"\nEpochs: {epochs}"
    )

    print(
        f"Batch size: {batch_size}"
    )

    print(
        f"Learning rate: {learning_rate}"
    )


    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------

    best_dice = -1.0

    history = []


    for epoch in range(
        1,
        epochs + 1
    ):

        print("\n" + "=" * 60)

        print(
            f"EPOCH {epoch}/{epochs}"
        )

        print("=" * 60)


        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_train_batches
        )


        validation = validate(
            model,
            valid_loader,
            criterion,
            device,
            max_val_batches
        )


        print(
            f"\nTrain Loss:      "
            f"{train_loss:.4f}"
        )

        print(
            f"Validation Loss: "
            f"{validation['loss']:.4f}"
        )

        print(
            f"Water IoU:       "
            f"{validation['iou']:.4f}"
        )

        print(
            f"Dice Score:      "
            f"{validation['dice']:.4f}"
        )

        print(
            f"Precision:       "
            f"{validation['precision']:.4f}"
        )

        print(
            f"Recall:          "
            f"{validation['recall']:.4f}"
        )


        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "iou": validation["iou"],
                "dice": validation["dice"],
                "precision": validation["precision"],
                "recall": validation["recall"]
            }
        )


        # Save best model using validation Dice
        if validation["dice"] > best_dice:

            best_dice = validation["dice"]

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": (
                        model.state_dict()
                    ),
                    "optimizer_state_dict": (
                        optimizer.state_dict()
                    ),
                    "validation_dice": best_dice,
                },
                BEST_MODEL_PATH
            )

            print(
                "\nBest DeepLabV3 model saved."
            )


        save_history(
            history
        )


    print("\n" + "=" * 60)

    print(
        "DeepLabV3 TRAINING COMPLETE"
    )

    print(
        f"Best validation Dice: "
        f"{best_dice:.4f}"
    )

    print(
        f"Best model:\n{BEST_MODEL_PATH}"
    )

    print(
        f"Training history:\n{HISTORY_PATH}"
    )


# ---------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None
    )

    return parser.parse_args()


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == "__main__":

    args = parse_args()

    train_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches
    )