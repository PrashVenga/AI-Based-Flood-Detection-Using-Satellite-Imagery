"""
System Performance Visualisation
FloodScope AI - Final Year Project
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "testing"

df = pd.read_csv(
    OUTPUT_DIR / "performance_test_summary.csv"
)

samples = df["sample"]

inference = df["mean_inference_seconds"]
pipeline = df["mean_pipeline_seconds"]
std = df["std_inference_seconds"]

x = np.arange(len(samples))
width = 0.30

fig, ax = plt.subplots(figsize=(9, 5.5))

bars1 = ax.bar(
    x - width / 2,
    inference,
    width,
    yerr=std,
    capsize=5,
    color="#1565C0",
    label="Mean model inference time",
    edgecolor="white"
)

bars2 = ax.bar(
    x + width / 2,
    pipeline,
    width,
    color="#64B5F6",
    label="Mean processing pipeline time",
    edgecolor="white"
)

# Numerical labels
for bars in [bars1, bars2]:

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.045,
            f"{height:.3f}",
            ha="center",
            fontsize=11,
            fontweight="bold"
        )

ax.set_title(
    "CPU Processing Performance Comparison",
    fontsize=16,
    fontweight="bold",
    pad=20
)

ax.set_ylabel("Processing Time (Seconds)")
ax.set_xlabel("Sentinel-1 Test Samples")

ax.set_xticks(x)
ax.set_xticklabels(samples)

ax.set_ylim(0, max(pipeline.max(), (inference + std).max()) + 0.15)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=2,
    frameon=False
)

fig.text(
    0.5,
    0.025,
    "Five measured executions per sample | "
    "Inference error bars: ±1 standard deviation",
    ha="center",
    fontsize=9,
    color="#555555"
)

plt.tight_layout(rect=[0, 0.08, 1, 1])

save_path = OUTPUT_DIR / "system_performance_comparison.png"

plt.savefig(
    save_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Performance graph saved to:", save_path)