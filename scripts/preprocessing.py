"""
Sen1Floods11 Preprocessing Pipeline
Final Year Project
AI-Based Flood Detection Using Satellite Imagery

This script:
1. Reads the official train/validation/test split CSV files
2. Loads Sentinel-1 VV and VH imagery
3. Loads corresponding hand-labelled masks
4. Calculates VV/VH normalisation statistics using TRAINING data only
5. Standardises Sentinel-1 imagery
6. Preserves -1 mask pixels as invalid / ignored
7. Converts imagery and masks into PyTorch tensors
8. Creates train, validation and test DataLoaders
9. Runs a small self-test when executed directly
"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader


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
# PROJECT PATHS
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "Sen1Floods11"
)

HAND_LABELLED_ROOT = (
    DATASET_ROOT
    / "data"
    / "flood_events"
    / "HandLabeled"
)

S1_DIR = HAND_LABELLED_ROOT / "S1Hand"
LABEL_DIR = HAND_LABELLED_ROOT / "LabelHand"

SPLIT_DIR = (
    DATASET_ROOT
    / "splits"
    / "flood_handlabeled"
)

TRAIN_CSV = SPLIT_DIR / "flood_train_data.csv"
VALID_CSV = SPLIT_DIR / "flood_valid_data.csv"
TEST_CSV = SPLIT_DIR / "flood_test_data.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "preprocessing"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

STATS_FILE = (
    OUTPUT_DIR
    / "normalisation_stats.json"
)


# ---------------------------------------------------------
# READ OFFICIAL SPLIT FILE
# ---------------------------------------------------------

def read_split_csv(csv_path):
    """
    Reads a Sen1Floods11 split CSV.

    Expected rows contain:
    Sentinel-1 filename
    Ground-truth label filename
    """

    samples = []

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split file not found:\n{csv_path}"
        )

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            s1_name = None
            label_name = None

            for value in row:

                value = value.strip()

                if value.endswith("_S1Hand.tif"):
                    s1_name = Path(value).name

                elif value.endswith("_LabelHand.tif"):
                    label_name = Path(value).name

            # Skip empty/header rows
            if s1_name is None:
                continue

            # If label name is not supplied,
            # derive it from the Sentinel-1 filename
            if label_name is None:

                label_name = s1_name.replace(
                    "_S1Hand.tif",
                    "_LabelHand.tif"
                )

            s1_path = S1_DIR / s1_name
            label_path = LABEL_DIR / label_name

            if not s1_path.exists():
                raise FileNotFoundError(
                    f"Sentinel-1 file missing:\n{s1_path}"
                )

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Label file missing:\n{label_path}"
                )

            chip_id = s1_name.replace(
                "_S1Hand.tif",
                ""
            )

            samples.append(
                {
                    "chip_id": chip_id,
                    "image": s1_path,
                    "label": label_path,
                }
            )

    return samples


# ---------------------------------------------------------
# CALCULATE TRAINING NORMALISATION STATISTICS
# ---------------------------------------------------------

def calculate_training_statistics(train_samples):
    """
    Calculates mean and standard deviation for
    VV and VH using TRAINING DATA ONLY.

    Non-finite pixels are ignored.
    """

    print("\nCalculating training normalisation statistics...")

    band_sum = np.zeros(
        2,
        dtype=np.float64
    )

    band_squared_sum = np.zeros(
        2,
        dtype=np.float64
    )

    band_count = np.zeros(
        2,
        dtype=np.int64
    )

    total = len(train_samples)

    for index, sample in enumerate(
        train_samples,
        start=1
    ):

        with rasterio.open(
            sample["image"]
        ) as src:

            image = src.read(
                [1, 2]
            ).astype(np.float32)

        for band in range(2):

            values = image[band]

            valid = np.isfinite(values)

            values = values[valid].astype(
                np.float64
            )

            band_sum[band] += values.sum()

            band_squared_sum[band] += (
                values ** 2
            ).sum()

            band_count[band] += values.size

        if index % 50 == 0 or index == total:

            print(
                f"Processed training images: "
                f"{index}/{total}"
            )


    means = (
        band_sum
        / band_count
    )

    variances = (
        band_squared_sum
        / band_count
    ) - (means ** 2)

    stds = np.sqrt(
        np.maximum(
            variances,
            1e-8
        )
    )

    stats = {
        "VV_mean": float(means[0]),
        "VV_std": float(stds[0]),
        "VH_mean": float(means[1]),
        "VH_std": float(stds[1]),
    }

    with STATS_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            stats,
            file,
            indent=4
        )

    print("\nNormalisation statistics:")

    print(
        f"VV mean: {stats['VV_mean']:.4f}"
    )

    print(
        f"VV std : {stats['VV_std']:.4f}"
    )

    print(
        f"VH mean: {stats['VH_mean']:.4f}"
    )

    print(
        f"VH std : {stats['VH_std']:.4f}"
    )

    print(
        f"\nStatistics saved to:\n{STATS_FILE}"
    )

    return stats


# ---------------------------------------------------------
# LOAD OR CALCULATE STATISTICS
# ---------------------------------------------------------

def get_normalisation_statistics(
    train_samples,
    recalculate=False
):

    if (
        STATS_FILE.exists()
        and not recalculate
    ):

        with STATS_FILE.open(
            "r",
            encoding="utf-8"
        ) as file:

            stats = json.load(file)

        print(
            "\nLoaded existing normalisation statistics."
        )

        return stats

    return calculate_training_statistics(
        train_samples
    )


# ---------------------------------------------------------
# PYTORCH DATASET
# ---------------------------------------------------------

class Sen1Floods11Dataset(Dataset):

    def __init__(
        self,
        samples,
        stats
    ):

        self.samples = samples

        self.mean = np.array(
            [
                stats["VV_mean"],
                stats["VH_mean"],
            ],
            dtype=np.float32
        ).reshape(2, 1, 1)

        self.std = np.array(
            [
                stats["VV_std"],
                stats["VH_std"],
            ],
            dtype=np.float32
        ).reshape(2, 1, 1)


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        index
    ):

        sample = self.samples[index]


        # ---------------------------------------------
        # LOAD SENTINEL-1 VV + VH
        # ---------------------------------------------

        with rasterio.open(
            sample["image"]
        ) as src:

            image = src.read(
                [1, 2]
            ).astype(np.float32)


        # ---------------------------------------------
        # NORMALISE
        # ---------------------------------------------

        image = (
            image - self.mean
        ) / self.std


        # Replace NaN / Inf pixels with 0 after
        # standardisation (0 = training mean)
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )


        # ---------------------------------------------
        # LOAD GROUND-TRUTH MASK
        # ---------------------------------------------

        with rasterio.open(
            sample["label"]
        ) as src:

            mask = src.read(
                1
            ).astype(np.int64)


        # Valid segmentation pixels:
        # 0 = non-water
        # 1 = water
        #
        # -1 remains in the mask and will later be
        # ignored using ignore_index=-1.

        valid_mask = (
            mask != -1
        )


        # ---------------------------------------------
        # CONVERT TO PYTORCH TENSORS
        # ---------------------------------------------

        image_tensor = torch.from_numpy(
            image
        ).float()

        mask_tensor = torch.from_numpy(
            mask
        ).long()

        valid_tensor = torch.from_numpy(
            valid_mask
        ).bool()


        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "chip_id": sample["chip_id"],
        }


# ---------------------------------------------------------
# CREATE DATASETS AND DATALOADERS
# ---------------------------------------------------------

def create_dataloaders(
    batch_size=2,
    num_workers=0
):

    print("\nReading official dataset splits...")

    train_samples = read_split_csv(
        TRAIN_CSV
    )

    valid_samples = read_split_csv(
        VALID_CSV
    )

    test_samples = read_split_csv(
        TEST_CSV
    )


    print(
        f"Training samples:   {len(train_samples)}"
    )

    print(
        f"Validation samples: {len(valid_samples)}"
    )

    print(
        f"Test samples:       {len(test_samples)}"
    )


    # Calculate statistics using training set only
    stats = get_normalisation_statistics(
        train_samples
    )


    train_dataset = Sen1Floods11Dataset(
        train_samples,
        stats
    )

    valid_dataset = Sen1Floods11Dataset(
        valid_samples,
        stats
    )

    test_dataset = Sen1Floods11Dataset(
        test_samples,
        stats
    )


    generator = torch.Generator()

    generator.manual_seed(
        SEED
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator
    )


    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )


    return (
        train_loader,
        valid_loader,
        test_loader,
        stats
    )


# ---------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------

def run_self_test():

    print("=" * 60)

    print(
        "SEN1FLOODS11 PREPROCESSING SELF-TEST"
    )

    print("=" * 60)


    (
        train_loader,
        valid_loader,
        test_loader,
        stats
    ) = create_dataloaders(
        batch_size=2,
        num_workers=0
    )


    batch = next(
        iter(train_loader)
    )


    images = batch["image"]

    masks = batch["mask"]

    valid_masks = batch[
        "valid_mask"
    ]


    print("\nBATCH CHECK")
    print("-" * 60)


    print(
        "Image batch shape:",
        images.shape
    )

    print(
        "Mask batch shape:",
        masks.shape
    )

    print(
        "Valid-mask shape:",
        valid_masks.shape
    )


    print(
        "\nImage dtype:",
        images.dtype
    )

    print(
        "Mask dtype:",
        masks.dtype
    )


    print(
        "\nImage minimum:",
        images.min().item()
    )

    print(
        "Image maximum:",
        images.max().item()
    )


    print(
        "\nMask values:",
        torch.unique(masks).tolist()
    )


    valid_pixels = (
        valid_masks.sum().item()
    )

    total_pixels = (
        valid_masks.numel()
    )


    print(
        "\nValid pixels in batch:",
        valid_pixels
    )

    print(
        "Invalid pixels in batch:",
        total_pixels - valid_pixels
    )


    print(
        "\nExample chip IDs:"
    )

    for chip in batch["chip_id"]:
        print(
            " -",
            chip
        )


    print("\nDATASET SIZES")
    print("-" * 60)


    print(
        "Train:",
        len(train_loader.dataset)
    )

    print(
        "Validation:",
        len(valid_loader.dataset)
    )

    print(
        "Test:",
        len(test_loader.dataset)
    )


    print(
        "\nPREPROCESSING STATUS: PASS"
    )


# ---------------------------------------------------------
# RUN SCRIPT
# ---------------------------------------------------------

if __name__ == "__main__":

    run_self_test()