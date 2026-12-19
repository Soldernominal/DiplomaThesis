
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

CSV_PATH = PROJECT_DIR / "results" / "results.csv"
PLOTS_DIR = PROJECT_DIR / "results" / "plots"

# Select which experiment to visualize.
EXPERIMENT_NAME = "baseline_001"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_results():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Results file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required_columns = [
        "experiment",
        "algorithm",
        "translation_error",
        "rotation_error",
        "inlier_rmse",
        "execution_time",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    # Select the requested experiment.
    df = df[df["experiment"] == EXPERIMENT_NAME].copy()

    if df.empty:
        raise ValueError(
            f"No results found for experiment: {EXPERIMENT_NAME}"
        )

    # Convert metric columns to numeric values.
    metric_columns = [
        "translation_error",
        "rotation_error",
        "inlier_rmse",
        "execution_time",
    ]

    for column in metric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=metric_columns)

    if df.empty:
        raise ValueError("No valid numerical results found.")

    return df


# --------------------------------------------------
# PLOT GENERATION
# --------------------------------------------------

def create_bar_plot(data, column, title, ylabel, filename):
    # Average results if an algorithm was executed multiple times.
    grouped = data.groupby("algorithm", sort=False)[column].mean()

    algorithms = grouped.index.tolist()
    values = grouped.values

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(algorithms, values)

    ax.set_title(title, fontsize=14)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Algorithm")

    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # Display numerical values above the bars.
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.3e}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()

    output_path = PLOTS_DIR / filename
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()

    print("\n========== GENERATING PLOTS ==========\n")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Number of measurements: {len(df)}")

    create_bar_plot(
        df,
        column="execution_time",
        title="Execution Time Comparison",
        ylabel="Execution Time (seconds)",
        filename="execution_time.png",
    )

    create_bar_plot(
        df,
        column="translation_error",
        title="Translation Error Comparison",
        ylabel="Translation Error (meters)",
        filename="translation_error.png",
    )

    create_bar_plot(
        df,
        column="rotation_error",
        title="Rotation Error Comparison",
        ylabel="Rotation Error (degrees)",
        filename="rotation_error.png",
    )

    create_bar_plot(
        df,
        column="inlier_rmse",
        title="Inlier RMSE Comparison",
        ylabel="Inlier RMSE (meters)",
        filename="inlier_rmse.png",
    )

    print("\nAll plots generated successfully!")


if __name__ == "__main__":
    main()
