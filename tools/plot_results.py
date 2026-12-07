#!/usr/bin/env python3
"""Turn the pipeline's CSV output into charts for the report and presentation.

Reads results/metrics.csv and results/histogram.csv, writes PNGs into results/.
Exits quietly with a message if matplotlib is unavailable.
"""

import csv
import os
import sys

RESULTS = "results"


def load_metrics(path):
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append({
                    "index": int(row["index"]),
                    "gpu": float(row["gpu_pipeline_ms"]),
                    "fft": float(row["gpu_fft_ms"]),
                    "cpu": float(row["cpu_pipeline_ms"]),
                    "speedup": float(row["speedup"]),
                })
            except (KeyError, ValueError):
                continue
    return rows


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts "
              "(pip install --user matplotlib)")
        return 1

    metrics_path = os.path.join(RESULTS, "metrics.csv")
    if not os.path.exists(metrics_path):
        print("no %s yet; run ./run.sh first" % metrics_path)
        return 1

    rows = load_metrics(metrics_path)
    if not rows:
        print("no usable rows in metrics.csv")
        return 1

    # Steady-state figures exclude the first image, which carries the one-off
    # CUDA context initialisation cost.
    steady = rows[1:] if len(rows) > 1 else rows

    # 1. per-image GPU vs CPU time
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([r["index"] for r in steady], [r["cpu"] for r in steady],
            label="CPU reference (box + Sobel + gamma)", linewidth=1.2)
    ax.plot([r["index"] for r in steady], [r["gpu"] for r in steady],
            label="GPU: NPP + custom kernels", linewidth=1.2)
    ax.plot([r["index"] for r in steady], [r["fft"] for r in steady],
            label="GPU: cuFFT low-pass", linewidth=1.2)
    ax.set_xlabel("image index")
    ax.set_ylabel("time per image (ms)")
    ax.set_yscale("log")
    ax.set_title("Per-image processing time, CPU vs GPU paths")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "chart_time_per_image.png"), dpi=130)
    plt.close(fig)

    # 2. mean time comparison
    mean_cpu = sum(r["cpu"] for r in steady) / len(steady)
    mean_gpu = sum(r["gpu"] for r in steady) / len(steady)
    mean_fft = sum(r["fft"] for r in steady) / len(steady)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    labels = ["CPU\nreference", "GPU\nNPP+kernels", "GPU\ncuFFT"]
    values = [mean_cpu, mean_gpu, mean_fft]
    bars = ax.bar(labels, values)
    ax.set_ylabel("mean time per image (ms)")
    ax.set_title("Mean per-image time (steady state, first image excluded)")
    for rect, value in zip(bars, values):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(),
                "%.3f ms" % value, ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "chart_mean_time.png"), dpi=130)
    plt.close(fig)

    # 3. aggregate intensity histogram
    histogram_path = os.path.join(RESULTS, "histogram.csv")
    if os.path.exists(histogram_path):
        intensities, counts = [], []
        with open(histogram_path, newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    intensities.append(int(row["intensity"]))
                    counts.append(int(row["pixel_count"]))
                except (KeyError, ValueError):
                    continue
        if intensities:
            fig, ax = plt.subplots(figsize=(9, 4.2))
            ax.bar(intensities, counts, width=1.0)
            ax.set_xlabel("edge magnitude (0-255)")
            ax.set_ylabel("pixel count across all images")
            ax.set_title("Aggregate edge-magnitude histogram (computed with Thrust)")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS, "chart_histogram.png"), dpi=130)
            plt.close(fig)

    print("charts written to %s/: chart_time_per_image.png, chart_mean_time.png, "
          "chart_histogram.png" % RESULTS)
    print("steady-state mean: CPU %.3f ms, GPU %.3f ms, speedup %.1fx"
          % (mean_cpu, mean_gpu, (mean_cpu / mean_gpu) if mean_gpu else 0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
