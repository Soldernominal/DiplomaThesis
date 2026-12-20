
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

EXPERIMENT_NAME = "benchmark_ideal_001"

ALGORITHMS = [
    "ICP Point-to-Point",
    "ICP Point-to-Plane",
    "Generalized ICP",
]

METRICS = [
    "execution_time",
    "translation_error",
    "rotation_error",
    "inlier_rmse",
]


def load_results():
    df = pd.read_csv(RESULTS_PATH)

    df = df[df["experiment"] == EXPERIMENT_NAME].copy()

    if df.empty:
        raise ValueError(
            f"No results found for experiment: {EXPERIMENT_NAME}"
        )

    print(df.groupby(["experiment", "algorithm"]).size())

    return df


def plot_boxplots(df):
    for metric in METRICS:
        data = [
            df[df["algorithm"] == algorithm][metric].dropna()
            for algorithm in ALGORITHMS
        ]

        plt.figure(figsize=(9, 5))
        plt.boxplot(data, tick_labels=ALGORITHMS, showmeans=True)

        plt.title(f"{metric.replace('_', ' ').title()} Distribution")
        plt.ylabel(metric.replace("_", " ").title())
        plt.xticks(rotation=10)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(PLOTS_DIR / f"{metric}_boxplot.png", dpi=300)
        plt.close()


def plot_execution_time_per_run(df):
    plt.figure(figsize=(10, 5))

    for algorithm in ALGORITHMS:
        algorithm_data = df[df["algorithm"] == algorithm]

        # Each algorithm has its own sequence of runs
        run_numbers = range(1, len(algorithm_data) + 1)

        plt.plot(
            run_numbers,
            algorithm_data["execution_time"].values,
            marker="o",
            label=algorithm
        )

    plt.title("Execution Time per Run")
    plt.xlabel("Run Number")
    plt.ylabel("Execution Time (seconds)")
    plt.xticks(range(1, 21))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "execution_time_per_run.png",
        dpi=300
    )
    plt.close()


def plot_cumulative_mean(df):
    plt.figure(figsize=(10, 5))

    for algorithm in ALGORITHMS:
        algorithm_data = df[df["algorithm"] == algorithm]

        cumulative_mean = (
            algorithm_data["execution_time"]
            .expanding()
            .mean()
        )

        run_numbers = range(1, len(algorithm_data) + 1)

        plt.plot(
            run_numbers,
            cumulative_mean.values,
            marker="o",
            label=algorithm
        )

    plt.title("Cumulative Mean Execution Time")
    plt.xlabel("Number of Runs")
    plt.ylabel("Cumulative Mean (seconds)")
    plt.xticks(range(1, 21))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "cumulative_mean_execution_time.png",
        dpi=300
    )
    plt.close()


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()

    plot_boxplots(df)
    plot_execution_time_per_run(df)
    plot_cumulative_mean(df)

    print("All plots generated successfully!")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
