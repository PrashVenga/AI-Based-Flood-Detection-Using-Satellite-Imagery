

"""
Sen1Floods11 Dataset Validator
Final Year Project - AI-Based Flood Detection Using Satellite Imagery

This script checks:

1. Required Sen1Floods11 folder structure
2. Sentinel-1 image and hand-labelled mask counts
3. Image-to-mask filename pairing
4. JRC permanent-water mask availability
5. Official train / validation / test split files
6. Train / validation / test overlap
7. GeoTIFF readability
8. Image dimensions and number of bands
9. Raster data types and CRS consistency
10. Ground-truth mask label values
11. Water / non-water pixel distribution
12. Missing or unusable files

The script does NOT modify the dataset.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import rasterio
except ImportError:
    rasterio = None


# ---------------------------------------------------------
# EXPECTED DATASET STRUCTURE
# ---------------------------------------------------------

REQUIRED_FOLDERS = [
    Path("data/flood_events/HandLabeled/S1Hand"),
    Path("data/flood_events/HandLabeled/LabelHand"),
    Path("data/flood_events/HandLabeled/JRCWaterHand"),
    Path("splits/flood_handlabeled"),
]

OPTIONAL_FOLDERS = [
    Path("data/flood_events/HandLabeled/S2Hand"),
    Path("data/flood_events/HandLabeled/S1OtsuLabelHand"),
    Path("data/flood_events/WeaklyLabeled"),
    Path("data/perm_water"),
]


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def resolve_dataset_root(path: Path) -> Path:
    """
    Accepts either:

    dataset/Sen1Floods11

    or a version folder such as:

    dataset/Sen1Floods11/v1.1
    """

    path = path.expanduser().resolve()

    if (path / "data").exists() and (path / "splits").exists():
        return path

    if path.exists():
        version_folders = sorted(
            folder
            for folder in path.iterdir()
            if folder.is_dir() and folder.name.lower().startswith("v")
        )

        for folder in version_folders:
            if (folder / "data").exists() and (folder / "splits").exists():
                return folder

    return path


def list_tiffs(folder: Path):
    """Return all .tif and .tiff files inside a folder."""

    if not folder.exists():
        return []

    return sorted(
        file
        for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in {".tif", ".tiff"}
    )


def normalise_chip_id(filename: str) -> str:
    """
    Converts related Sen1Floods11 filenames to the same chip ID.

    Example:

    Bolivia_103757_S1Hand.tif
    Bolivia_103757_LabelHand.tif
    Bolivia_103757_JRCWaterHand.tif

    all become:

    Bolivia_103757
    """

    stem = Path(filename).stem

    suffixes = [
        "_S1Hand",
        "_LabelHand",
        "_JRCWaterHand",
        "_S1OtsuLabelHand",
        "_S2Hand",
        "_S1",
        "_Label",
        "_QC",
    ]

    for suffix in suffixes:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]

    return stem


def inspect_raster(path: Path):
    """
    Reads basic GeoTIFF properties.

    Returns:
        readable
        error
        metadata
    """

    if rasterio is None:
        return False, "Rasterio is not installed.", None

    try:
        with rasterio.open(path) as src:

            metadata = {
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "dtype": ",".join(src.dtypes),
                "crs": str(src.crs),
                "nodata": src.nodata,
                "driver": src.driver,
            }

            return True, "", metadata

    except Exception as exc:

        return (
            False,
            f"{type(exc).__name__}: {exc}",
            None,
        )


def read_split_chip_ids(csv_path: Path):
    """
    Reads chip IDs from an official Sen1Floods11 split CSV.

    Each row is treated as one sample where possible.

    If several TIFF paths occur in the same row, they are
    converted to the same chip ID so the sample is not
    accidentally counted several times.
    """

    chip_ids = set()

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.reader(file)

        for row in reader:

            row_ids = set()

            for value in row:

                value = value.strip()

                if not value:
                    continue

                lower_value = value.lower()

                # Skip common headers
                if lower_value in {
                    "image",
                    "images",
                    "filename",
                    "file",
                    "path",
                    "s1",
                    "label",
                    "mask",
                }:
                    continue

                # Prefer TIFF paths
                if lower_value.endswith((".tif", ".tiff")):

                    filename = Path(value).name

                    row_ids.add(
                        normalise_chip_id(filename)
                    )

            # If the CSV contains a simple chip ID instead
            # of a TIFF path, use the first non-empty value.
            if not row_ids:

                for value in row:

                    value = value.strip()

                    if value:

                        lower_value = value.lower()

                        if lower_value not in {
                            "image",
                            "images",
                            "filename",
                            "file",
                            "path",
                            "s1",
                            "label",
                            "mask",
                        }:

                            row_ids.add(
                                normalise_chip_id(
                                    Path(value).name
                                )
                            )

                            break

            chip_ids.update(row_ids)

    return chip_ids


def identify_split_type(filename: str):

    name = filename.lower()

    if "train" in name:
        return "train"

    if "valid" in name or "val" in name:
        return "validation"

    if "test" in name:
        return "test"

    return None


def inspect_mask_values(mask_files):
    """
    Counts pixel values across all hand-labelled masks.

    Expected values may include:

    -1 = invalid / no data
     0 = non-water
     1 = water
    """

    pixel_counts = Counter()

    unreadable_masks = []

    for index, mask_path in enumerate(mask_files, start=1):

        try:

            with rasterio.open(mask_path) as src:

                mask = src.read(1)

                values, counts = np.unique(
                    mask,
                    return_counts=True
                )

                for value, count in zip(values, counts):

                    pixel_counts[
                        float(value)
                    ] += int(count)

        except Exception as exc:

            unreadable_masks.append(
                (
                    mask_path,
                    f"{type(exc).__name__}: {exc}",
                )
            )

        if index % 100 == 0 or index == len(mask_files):

            print(
                f"Checked mask values: "
                f"{index}/{len(mask_files)}"
            )

    return pixel_counts, unreadable_masks


def write_text_report(path: Path, lines):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# ---------------------------------------------------------
# MAIN VALIDATION FUNCTION
# ---------------------------------------------------------

def validate(dataset_path: Path, output_dir: Path):

    if rasterio is None:

        print(
            "\nRasterio is not installed."
        )

        print(
            "Install it using:"
        )

        print(
            "pip install rasterio"
        )

        return 2


    root = resolve_dataset_root(dataset_path)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    print("\n" + "=" * 60)
    print("SEN1FLOODS11 DATASET VALIDATOR")
    print("=" * 60)

    print(
        f"\nResolved dataset root:\n{root}"
    )


    report = [

        "SEN1FLOODS11 DATASET VALIDATION REPORT",

        "=" * 60,

        f"Dataset root: {root}",

        "",

        "1. DATASET FOLDER STRUCTURE",

    ]


    # -----------------------------------------------------
    # 1. FOLDER CHECK
    # -----------------------------------------------------

    required_missing = []


    for relative_path in REQUIRED_FOLDERS:

        full_path = root / relative_path

        exists = full_path.exists()

        report.append(

            f"{'[PASS]' if exists else '[FAIL]'} "
            f"{relative_path}"

        )

        if not exists:

            required_missing.append(
                relative_path
            )


    report.append("")

    report.append(
        "Optional dataset folders:"
    )


    for relative_path in OPTIONAL_FOLDERS:

        full_path = root / relative_path

        report.append(

            f"{'[FOUND]' if full_path.exists() else '[NOT FOUND]'} "
            f"{relative_path}"

        )


    if required_missing:

        report.extend(
            [
                "",
                "VALIDATION STATUS: FAILED",
                "Required dataset folders are missing.",
            ]
        )

        report_path = (
            output_dir
            / "sen1floods11_validation_report.txt"
        )

        write_text_report(
            report_path,
            report
        )

        print(
            "\n".join(report)
        )

        return 1


    # -----------------------------------------------------
    # DATA PATHS
    # -----------------------------------------------------

    s1_dir = (
        root
        / "data/flood_events/HandLabeled/S1Hand"
    )

    label_dir = (
        root
        / "data/flood_events/HandLabeled/LabelHand"
    )

    jrc_dir = (
        root
        / "data/flood_events/HandLabeled/JRCWaterHand"
    )

    splits_dir = (
        root
        / "splits/flood_handlabeled"
    )


    s1_files = list_tiffs(s1_dir)

    label_files = list_tiffs(label_dir)

    jrc_files = list_tiffs(jrc_dir)


    # -----------------------------------------------------
    # 2. IMAGE / LABEL PAIRING
    # -----------------------------------------------------

    s1_map = {

        normalise_chip_id(path.name): path

        for path in s1_files
    }


    label_map = {

        normalise_chip_id(path.name): path

        for path in label_files
    }


    jrc_map = {

        normalise_chip_id(path.name): path

        for path in jrc_files
    }


    s1_ids = set(s1_map)

    label_ids = set(label_map)

    jrc_ids = set(jrc_map)


    matched_image_labels = (
        s1_ids & label_ids
    )


    missing_labels = sorted(
        s1_ids - label_ids
    )


    labels_without_images = sorted(
        label_ids - s1_ids
    )


    missing_jrc = sorted(
        s1_ids - jrc_ids
    )


    report.extend(
        [

            "",

            "2. IMAGE AND LABEL PAIRING",

            f"Sentinel-1 images: {len(s1_files)}",

            f"Hand-labelled masks: {len(label_files)}",

            f"JRC permanent-water masks: {len(jrc_files)}",

            (
                "Matched Sentinel-1 / label pairs: "
                f"{len(matched_image_labels)}"
            ),

            (
                "Images missing hand labels: "
                f"{len(missing_labels)}"
            ),

            (
                "Labels missing Sentinel-1 images: "
                f"{len(labels_without_images)}"
            ),

            (
                "Sentinel-1 images missing JRC masks: "
                f"{len(missing_jrc)}"
            ),

        ]
    )


    # -----------------------------------------------------
    # 3. OFFICIAL DATA SPLITS
    # -----------------------------------------------------

    split_csvs = sorted(
        splits_dir.glob("*.csv")
    )


    split_entries = {

        "train": set(),

        "validation": set(),

        "test": set(),

    }


    report.extend(
        [
            "",
            "3. OFFICIAL TRAIN / VALIDATION / TEST SPLITS",
        ]
    )


    for csv_path in split_csvs:

        split_type = identify_split_type(
            csv_path.name
        )


        if split_type is None:

            report.append(

                f"[INFO] {csv_path.name} "
                f"was not classified as train/validation/test."

            )

            continue


        chip_ids = read_split_chip_ids(
            csv_path
        )


        split_entries[
            split_type
        ].update(chip_ids)


        report.append(

            f"[PASS] {csv_path.name}: "
            f"{len(chip_ids)} unique samples"

        )


    train_ids = split_entries["train"]

    validation_ids = split_entries[
        "validation"
    ]

    test_ids = split_entries["test"]


    train_val_overlap = (
        train_ids & validation_ids
    )


    train_test_overlap = (
        train_ids & test_ids
    )


    val_test_overlap = (
        validation_ids & test_ids
    )


    report.extend(
        [

            "",

            f"Training samples: {len(train_ids)}",

            (
                "Validation samples: "
                f"{len(validation_ids)}"
            ),

            f"Test samples: {len(test_ids)}",

            (
                "Train / validation overlap: "
                f"{len(train_val_overlap)}"
            ),

            (
                "Train / test overlap: "
                f"{len(train_test_overlap)}"
            ),

            (
                "Validation / test overlap: "
                f"{len(val_test_overlap)}"
            ),

        ]
    )


    # -----------------------------------------------------
    # 4. GEOTIFF VALIDATION
    # -----------------------------------------------------

    report.extend(
        [
            "",
            "4. GEOTIFF READABILITY AND RASTER PROPERTIES",
        ]
    )


    unreadable_files = []

    image_shapes = Counter()

    label_shapes = Counter()

    image_dtypes = Counter()

    label_dtypes = Counter()

    image_crs = Counter()

    label_crs = Counter()

    image_nodata = Counter()

    label_nodata = Counter()


    inventory_rows = []


    all_files = (

        [
            ("Sentinel-1", path)
            for path in s1_files
        ]

        +

        [
            ("Label", path)
            for path in label_files
        ]

        +

        [
            ("JRC", path)
            for path in jrc_files
        ]

    )


    for index, (kind, path) in enumerate(
        all_files,
        start=1
    ):

        readable, error, metadata = (
            inspect_raster(path)
        )


        if not readable:

            unreadable_files.append(
                (kind, path, error)
            )

            inventory_rows.append(
                [
                    kind,
                    path.name,
                    "NO",
                    "",
                    "",
                    "",
                    "",
                    "",
                    error,
                ]
            )


        else:

            shape = (

                metadata["width"],

                metadata["height"],

                metadata["bands"],

            )


            if kind == "Sentinel-1":

                image_shapes[shape] += 1

                image_dtypes[
                    metadata["dtype"]
                ] += 1

                image_crs[
                    metadata["crs"]
                ] += 1

                image_nodata[
                    str(metadata["nodata"])
                ] += 1


            elif kind == "Label":

                label_shapes[shape] += 1

                label_dtypes[
                    metadata["dtype"]
                ] += 1

                label_crs[
                    metadata["crs"]
                ] += 1

                label_nodata[
                    str(metadata["nodata"])
                ] += 1


            inventory_rows.append(
                [

                    kind,

                    path.name,

                    "YES",

                    metadata["width"],

                    metadata["height"],

                    metadata["bands"],

                    metadata["dtype"],

                    metadata["crs"],

                    "",

                ]
            )


        if (
            index % 100 == 0
            or index == len(all_files)
        ):

            print(

                "Checked GeoTIFF files: "
                f"{index}/{len(all_files)}"

            )


    report.append(
        f"Unreadable GeoTIFF files: "
        f"{len(unreadable_files)}"
    )


    report.append(
        "\nSentinel-1 raster shapes:"
    )


    for shape, count in image_shapes.most_common():

        width, height, bands = shape

        report.append(

            f"  {width} x {height}, "
            f"{bands} band(s): "
            f"{count} file(s)"

        )


    report.append(
        "\nHand-labelled mask shapes:"
    )


    for shape, count in label_shapes.most_common():

        width, height, bands = shape

        report.append(

            f"  {width} x {height}, "
            f"{bands} band(s): "
            f"{count} file(s)"

        )


    report.append(
        "\nSentinel-1 data types:"
    )


    for dtype, count in image_dtypes.items():

        report.append(
            f"  {dtype}: {count}"
        )


    report.append(
        "\nLabel data types:"
    )


    for dtype, count in label_dtypes.items():

        report.append(
            f"  {dtype}: {count}"
        )


    report.append(
        "\nSentinel-1 CRS values:"
    )


    for crs, count in image_crs.items():

        report.append(
            f"  {crs}: {count}"
        )


    # -----------------------------------------------------
    # 5. GROUND-TRUTH MASK VALUES
    # -----------------------------------------------------

    report.extend(
        [
            "",
            "5. GROUND-TRUTH MASK VALUES",
        ]
    )


    mask_pixel_counts, mask_errors = (
        inspect_mask_values(label_files)
    )


    total_pixels = sum(
        mask_pixel_counts.values()
    )


    for value in sorted(
        mask_pixel_counts.keys()
    ):

        count = mask_pixel_counts[value]

        percentage = (

            (count / total_pixels) * 100

            if total_pixels > 0

            else 0

        )


        report.append(

            f"Mask value {value:g}: "
            f"{count:,} pixels "
            f"({percentage:.2f}%)"

        )


    # -----------------------------------------------------
    # 6. WATER / NON-WATER DISTRIBUTION
    # -----------------------------------------------------

    report.extend(
        [
            "",
            "6. WATER / NON-WATER PIXEL DISTRIBUTION",
        ]
    )


    non_water = mask_pixel_counts.get(
        0.0,
        0
    )


    water = mask_pixel_counts.get(
        1.0,
        0
    )


    valid_pixels = (
        non_water + water
    )


    if valid_pixels > 0:

        non_water_percentage = (

            non_water
            / valid_pixels
            * 100
        )


        water_percentage = (

            water
            / valid_pixels
            * 100
        )


        report.append(

            f"Non-water pixels: "
            f"{non_water:,} "
            f"({non_water_percentage:.2f}%)"

        )


        report.append(

            f"Water pixels: "
            f"{water:,} "
            f"({water_percentage:.2f}%)"

        )


    invalid_pixels = (

        total_pixels
        - valid_pixels
    )


    report.append(

        f"Other / invalid pixels: "
        f"{invalid_pixels:,}"

    )


    # -----------------------------------------------------
    # 7. FINAL STATUS
    # -----------------------------------------------------

    split_files_present = (

        bool(train_ids)

        and bool(validation_ids)

        and bool(test_ids)

    )


    validation_pass = (

        not required_missing

        and not missing_labels

        and not labels_without_images

        and not unreadable_files

        and not mask_errors

        and not train_val_overlap

        and not train_test_overlap

        and not val_test_overlap

        and split_files_present

    )


    report.extend(
        [
            "",
            "7. FINAL VALIDATION STATUS",
            "",
            (
                "VALIDATION STATUS: PASS"
                if validation_pass
                else "VALIDATION STATUS: REVIEW REQUIRED"
            ),
        ]
    )


    # -----------------------------------------------------
    # SAVE MAIN REPORT
    # -----------------------------------------------------

    report_path = (

        output_dir
        / "sen1floods11_validation_report.txt"

    )


    write_text_report(
        report_path,
        report
    )


    # -----------------------------------------------------
    # SAVE FILE INVENTORY
    # -----------------------------------------------------

    inventory_path = (

        output_dir
        / "dataset_file_inventory.csv"

    )


    with inventory_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "type",
                "filename",
                "readable",
                "width",
                "height",
                "bands",
                "dtype",
                "crs",
                "error",
            ]
        )

        writer.writerows(
            inventory_rows
        )


    # -----------------------------------------------------
    # SAVE UNREADABLE FILES
    # -----------------------------------------------------

    unreadable_path = (

        output_dir
        / "unreadable_files.csv"

    )


    with unreadable_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "type",
                "filename",
                "error",
            ]
        )


        for kind, path, error in unreadable_files:

            writer.writerow(
                [
                    kind,
                    path.name,
                    error,
                ]
            )


    # -----------------------------------------------------
    # SAVE SHORT VALIDATION SUMMARY
    # -----------------------------------------------------

    summary_path = (

        output_dir
        / "dataset_validation_summary.txt"

    )


    summary_lines = [

        "SEN1FLOODS11 DATASET VALIDATION SUMMARY",

        "=" * 60,

        f"Sentinel-1 images: {len(s1_files)}",

        f"Hand-labelled masks: {len(label_files)}",

        f"JRC permanent-water masks: {len(jrc_files)}",

        f"Matched image-label pairs: {len(matched_image_labels)}",

        f"Training samples: {len(train_ids)}",

        f"Validation samples: {len(validation_ids)}",

        f"Test samples: {len(test_ids)}",

        f"Unreadable files: {len(unreadable_files)}",

        f"Water pixels: {water:,}",

        f"Non-water pixels: {non_water:,}",

        (
            "Status: PASS"
            if validation_pass
            else "Status: REVIEW REQUIRED"
        ),

    ]


    write_text_report(
        summary_path,
        summary_lines
    )


    # -----------------------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------------------

    print("\n")
    print("\n".join(report))


    print(
        f"\nFull report saved to:\n{report_path}"
    )


    print(
        f"\nSummary saved to:\n{summary_path}"
    )


    print(
        f"\nFile inventory saved to:\n{inventory_path}"
    )


    print(
        f"\nUnreadable file list saved to:\n{unreadable_path}"
    )


    return (
        0
        if validation_pass
        else 3
    )


# ---------------------------------------------------------
# COMMAND LINE ARGUMENTS
# ---------------------------------------------------------

def parse_args():

    parser = argparse.ArgumentParser(

        description=(
            "Validate the Sen1Floods11 dataset "
            "before preprocessing and model training."
        )

    )


    parser.add_argument(

        "dataset_path",

        type=Path,

        help=(
            "Path to the Sen1Floods11 dataset folder."
        ),

    )


    parser.add_argument(

        "--output",

        type=Path,

        default=(
            Path("outputs")
            / "dataset_validation"
        ),

        help=(
            "Folder where validation outputs are saved."
        ),

    )


    return parser.parse_args()


# ---------------------------------------------------------
# RUN SCRIPT
# ---------------------------------------------------------

def main():

    args = parse_args()

    exit_code = validate(

        args.dataset_path,

        args.output.resolve(),

    )

    raise SystemExit(
        exit_code
    )


if __name__ == "__main__":
    main()



