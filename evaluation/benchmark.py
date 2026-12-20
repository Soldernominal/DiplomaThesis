
from pathlib import Path
import sys
import time
import csv
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from registration.compare_icp import (
    load_data,
    run_point_to_point,
    run_point_to_plane,
    run_generalized_icp,
    calculate_errors,
)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

N_RUNS = 20
EXPERIMENT_NAME = "benchmark_ideal_001"

RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

RAW_RESULTS_PATH = RESULTS_DIR / "benchmark_results.csv"
STATISTICS_PATH = RESULTS_DIR / "statistics.csv"

ALGORITHMS = {
    "ICP Point-to-Point": run_point_to_point,
    "ICP Point-to-Plane": run_point_to_plane,
    "Generalized ICP": run_generalized_icp,
}


# --------------------------------------------------
# BENCHMARK
# --------------------------------------------------

def run_benchmark():
    source, target, ground_truth = load_data()

    initial_transform = __import__("numpy").eye(4)

    rows = []

    print("\n========== BENCHMARK ==========\n")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Measured runs per algorithm: {N_RUNS}")

    for name, algorithm in ALGORITHMS.items():

        print(f"\nRunning {name}...")

        # Warm-up run: not included in measurements.
        algorithm(source, target, initial_transform.copy())

        for run_number in range(1, N_RUNS + 1):

            start_time = time.perf_counter()

            result = algorithm(
                source,
                target,
                initial_transform.copy()
            )

            execution_time = time.perf_counter() - start_time

            translation_error, rotation_error = calculate_errors(
                result.transformation,
                ground_truth
            )

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "experiment": EXPERIMENT_NAME,
                "algorithm": name,
                "run": run_number,
                "translation_error": translation_error,
                "rotation_error": rotation_error,
                "fitness": result.fitness,
                "inlier_rmse": result.inlier_rmse,
                "execution_time": execution_time,
            }

            rows.append(row)

            print(
                f"  Run {run_number:02d}/{N_RUNS}: "
                f"time={execution_time:.6f}s, "
                f"RMSE={result.inlier_rmse:.8f}"
            )

    return pd.DataFrame(rows)


# --------------------------------------------------
# SAVE RAW RESULTS
# --------------------------------------------------

def save_raw_results(df):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    file_exists = RAW_RESULTS_PATH.exists()

    df.to_csv(
        RAW_RESULTS_PATH,
        mode="a",
        index=False,
        header=not file_exists,
    )

    print(f"\nRaw results saved to: {RAW_RESULTS_PATH}")


# --------------------------------------------------
# STATISTICAL ANALYSIS
# --------------------------------------------------

def calculate_statistics(df):

    metrics = [
        "translation_error",
        "rotation_error",
        "fitness",
        "inlier_rmse",
        "execution_time",
    ]

    statistics = (
        df.groupby("algorithm")[metrics]
        .agg(["mean", "median", "std", "min", "max"])
    )

    # Flatten multi-level column names.
    statistics.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in statistics.columns
    ]

    statistics = statistics.reset_index()

    statistics.to_csv(STATISTICS_PATH, index=False)

    print(f"Statistics saved to: {STATISTICS_PATH}")

    print("\n========== STATISTICAL SUMMARY ==========\n")
    print(statistics.to_string(index=False))

    return statistics


# --------------------------------------------------
# BOX PLOTS
# --------------------------------------------------

def create_boxplots(df):

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plots = [
        (
            "execution_time",
            "Execution Time",
            "Time (seconds)",
            "execution_time_boxplot.png",
        ),
        (
            "translation_error",
            "Translation Error",
            "Error (meters)",
            "translation_error_boxplot.png",
        ),
        (
            "rotation_error",
            "Rotation Error",
            "Error (degrees)",
            "rotation_error_boxplot.png",
        ),
        (
            "inlier_rmse",
            "Inlier RMSE",
            "RMSE (meters)",
            "rmse_boxplot.png",
        ),
    ]

    for column, title, ylabel, filename in plots:

        fig, ax = plt.subplots(figsize=(10, 6))

        algorithms = list(ALGORITHMS.keys())

        data = [
            df[df["algorithm"] == algorithm][column].dropna().values
            for algorithm in algorithms
        ]

        ax.boxplot(
            data,
            tick_labels=algorithms,
            showmeans=True,
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Algorithm")
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        plt.xticks(rotation=10, ha="right")
        plt.tight_layout()

        output_path = PLOTS_DIR / filename
        plt.savefig(output_path, dpi=300)
        plt.close(fig)

        print(f"Plot saved: {output_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    df = run_benchmark()

    save_raw_results(df)

    calculate_statistics(df)

    create_boxplots(df)

    print("\nBenchmark completed successfully!")


if __name__ == "__main__":
    main()
