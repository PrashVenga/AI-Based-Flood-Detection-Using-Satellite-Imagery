"""
System Performance and Prediction Consistency Testing
FloodScope AI - Final Year Project
"""

import csv
import time
from pathlib import Path

import numpy as np

from inference import (
    load_trained_model,
    load_normalisation_statistics,
    run_inference,
    export_segmentation
)

from prototype_visualisation import create_visualisations


# ---------------------------------------------------------
# TEST CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_DIR = PROJECT_ROOT / "sample_images"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "testing"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPETITIONS = 5

SAMPLES = {
    "USA": "USA_1049586_S1Hand.tif",
    "India": "India_952728_S1Hand.tif",
    "Paraguay": "Paraguay_1029191_S1Hand.tif"
}


# ---------------------------------------------------------
# PERFORMANCE TESTING
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("FLOODSCOPE AI - SYSTEM PERFORMANCE TESTING")
    print("=" * 65)

    model, epoch, _ = load_trained_model()

    stats = load_normalisation_statistics()

    print("Model: U-Net ResNet50")
    print("Checkpoint epoch:", epoch)
    print("Processing device: CPU")
    print("Repetitions per sample:", REPETITIONS)

    detailed_results = []
    summary_results = []

    for country, filename in SAMPLES.items():

        image_path = SAMPLE_DIR / filename

        print("\n" + "=" * 65)
        print("TEST SAMPLE:", country)
        print("=" * 65)

        # Warm-up execution (excluded from timing results)
        warmup = run_inference(
            image_path, model, stats
        )

        create_visualisations(warmup)
        export_segmentation(warmup)

        reference_mask = warmup["prediction"].copy()

        inference_times = []
        pipeline_times = []
        consistency_results = []

        for run in range(1, REPETITIONS + 1):

            pipeline_start = time.perf_counter()

            result = run_inference(
                image_path, model, stats
            )

            create_visualisations(result)

            export_segmentation(result)

            pipeline_time = (
                time.perf_counter() - pipeline_start
            )

            inference_time = result["inference_time"]

            coverage = result["coverage"]

            # Compare every predicted pixel
            consistent = np.array_equal(
                reference_mask,
                result["prediction"]
            )

            inference_times.append(inference_time)
            pipeline_times.append(pipeline_time)
            consistency_results.append(consistent)

            status = "PASS" if consistent else "FAIL"

            detailed_results.append({
                "sample": country,
                "run": run,
                "inference_time_seconds": inference_time,
                "pipeline_time_seconds": pipeline_time,
                "water_pixels": coverage["water_pixels"],
                "water_coverage_percent":
                    coverage["water_percentage"],
                "prediction_consistency": status
            })

            print(
                f"Run {run} | "
                f"Inference: {inference_time:.3f} s | "
                f"Pipeline: {pipeline_time:.3f} s | "
                f"Consistency: {status}"
            )

        summary = {
            "sample": country,
            "repetitions": REPETITIONS,
            "mean_inference_seconds":
                np.mean(inference_times),
            "minimum_inference_seconds":
                np.min(inference_times),
            "maximum_inference_seconds":
                np.max(inference_times),
            "std_inference_seconds":
                np.std(inference_times, ddof=1),
            "mean_pipeline_seconds":
                np.mean(pipeline_times),
            "prediction_consistency":
                "PASS" if all(consistency_results) else "FAIL"
        }

        summary_results.append(summary)


    # -----------------------------------------------------
    # DISPLAY SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("PERFORMANCE TEST SUMMARY")
    print("=" * 65)

    for summary in summary_results:

        print("\nSample:", summary["sample"])

        print(
            f"Mean inference time: "
            f"{summary['mean_inference_seconds']:.3f} s"
        )

        print(
            f"Minimum inference time: "
            f"{summary['minimum_inference_seconds']:.3f} s"
        )

        print(
            f"Maximum inference time: "
            f"{summary['maximum_inference_seconds']:.3f} s"
        )

        print(
            f"Standard deviation: "
            f"{summary['std_inference_seconds']:.3f} s"
        )

        print(
            f"Mean pipeline time: "
            f"{summary['mean_pipeline_seconds']:.3f} s"
        )

        print(
            "Prediction consistency:",
            summary["prediction_consistency"]
        )


    # -----------------------------------------------------
    # SAVE TESTING RESULTS
    # -----------------------------------------------------

    files_to_save = [
        (
            "performance_test_runs.csv",
            detailed_results
        ),
        (
            "performance_test_summary.csv",
            summary_results
        )
    ]

    for filename, rows in files_to_save:

        with (OUTPUT_DIR / filename).open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 65)
    print("Total measured executions:", len(detailed_results))

    print(
        "Overall prediction consistency:",
        "PASS" if all(
            row["prediction_consistency"] == "PASS"
            for row in detailed_results
        ) else "FAIL"
    )

    print("PERFORMANCE TESTING: COMPLETE")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()