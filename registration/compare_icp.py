
from pathlib import Path
import time
import copy
import csv
from datetime import datetime

import numpy as np
import open3d as o3d


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "generator" / "generated_clouds_3d"

SOURCE_PATH = DATA_DIR / "source.ply"
TARGET_PATH = DATA_DIR / "target.ply"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.txt"

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_PATH = RESULTS_DIR / "results.csv"

EXPERIMENT_NAME = "baseline_001"

MAX_CORRESPONDENCE_DISTANCE = 0.5
MAX_ITERATIONS = 100


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_data():
    source = o3d.io.read_point_cloud(str(SOURCE_PATH))
    target = o3d.io.read_point_cloud(str(TARGET_PATH))

    ground_truth = np.loadtxt(GROUND_TRUTH_PATH)

    if source.is_empty() or target.is_empty():
        raise ValueError("Source or Target point cloud is empty.")

    return source, target, ground_truth


# --------------------------------------------------
# ICP implementations
# --------------------------------------------------

def run_point_to_point(source, target, initial_transform):
    return o3d.pipelines.registration.registration_icp(
        source,
        target,
        MAX_CORRESPONDENCE_DISTANCE,
        initial_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=MAX_ITERATIONS
        )
    )


def run_point_to_plane(source, target, initial_transform):
    source_copy = copy.deepcopy(source)
    target_copy = copy.deepcopy(target)

    source_copy.estimate_normals()
    target_copy.estimate_normals()

    return o3d.pipelines.registration.registration_icp(
        source_copy,
        target_copy,
        MAX_CORRESPONDENCE_DISTANCE,
        initial_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=MAX_ITERATIONS
        )
    )


def run_generalized_icp(source, target, initial_transform):
    return o3d.pipelines.registration.registration_generalized_icp(
        source,
        target,
        MAX_CORRESPONDENCE_DISTANCE,
        initial_transform,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=MAX_ITERATIONS
        )
    )


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def calculate_errors(estimated_transform, ground_truth):
    # Translation error
    translation_error = np.linalg.norm(
        estimated_transform[:3, 3] - ground_truth[:3, 3]
    )

    # Rotation error
    relative_rotation = (
        estimated_transform[:3, :3].T @ ground_truth[:3, :3]
    )

    trace = np.trace(relative_rotation)
    cos_angle = np.clip((trace - 1) / 2, -1.0, 1.0)

    rotation_error = np.degrees(np.arccos(cos_angle))

    return translation_error, rotation_error


# --------------------------------------------------
# Save results
# --------------------------------------------------

def save_results(rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "timestamp",
        "experiment",
        "algorithm",
        "source_points",
        "target_points",
        "max_correspondence_distance",
        "max_iterations",
        "translation_error",
        "rotation_error",
        "fitness",
        "inlier_rmse",
        "execution_time"
    ]

    file_exists = RESULTS_PATH.exists()

    with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if not file_exists or RESULTS_PATH.stat().st_size == 0:
            writer.writeheader()

        writer.writerows(rows)

    print(f"Results saved to: {RESULTS_PATH}")


# --------------------------------------------------
# Experiment
# --------------------------------------------------

def main():
    source, target, ground_truth = load_data()

    initial_transform = np.eye(4)

    algorithms = {
        "ICP Point-to-Point": run_point_to_point,
        "ICP Point-to-Plane": run_point_to_plane,
        "Generalized ICP": run_generalized_icp
    }

    print("\n========== REGISTRATION RESULTS ==========\n")

    csv_rows = []

    for name, algorithm in algorithms.items():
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

        print(f"{name}")
        print(f"  Translation error: {translation_error:.6f} m")
        print(f"  Rotation error:    {rotation_error:.6f} deg")
        print(f"  Fitness:           {result.fitness:.6f}")
        print(f"  Inlier RMSE:       {result.inlier_rmse:.6f} m")
        print(f"  Execution time:    {execution_time:.6f} s")
        print()

        csv_rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "experiment": EXPERIMENT_NAME,
            "algorithm": name,
            "source_points": len(source.points),
            "target_points": len(target.points),
            "max_correspondence_distance": MAX_CORRESPONDENCE_DISTANCE,
            "max_iterations": MAX_ITERATIONS,
            "translation_error": translation_error,
            "rotation_error": rotation_error,
            "fitness": result.fitness,
            "inlier_rmse": result.inlier_rmse,
            "execution_time": execution_time
        })

    save_results(csv_rows)

    print("===========================================\n")


if __name__ == "__main__":
    main()
