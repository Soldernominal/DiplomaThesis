"""
2D point-cloud generator for testing point-cloud registration algorithms.

Requirements:
    pip install numpy matplotlib

Run:
    python point_cloud_generator.py

Controls in the plot:
    - Use the sliders to rotate and translate the target cloud.
    - "New shape" creates a new asymmetric source cloud.
    - "Save clouds" saves source.csv, target.csv, and ground_truth.txt
      in the current working directory.

The target is generated from the source using a known rigid transformation:
    target = source @ R.T + t

This is a 2D prototype. It is useful for testing the experiment pipeline
before moving to 3D ICP/GICP/VGICP/NDT implementations.
"""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider


OUTPUT_DIR = Path("generated_clouds")


def make_asymmetric_cloud(rng: np.random.Generator, n_points: int = 500) -> np.ndarray:
    """Sample points along an asymmetric, room-like outline, with small noise."""
    # An asymmetric polygon resembling a room with a recess.
    polygon = np.array([
        [0.0, 0.0],
        [6.0, 0.0],
        [6.0, 2.0],
        [4.2, 2.0],
        [4.2, 3.5],
        [2.5, 3.5],
        [2.5, 5.0],
        [0.0, 5.0],
    ], dtype=float)

    # Sample edges in proportion to their lengths.
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    probabilities = lengths / lengths.sum()
    edge_ids = rng.choice(len(edges), size=n_points, p=probabilities)
    along = rng.random(n_points)

    points = polygon[edge_ids] + edges[edge_ids] * along[:, None]

    # Small sensor-like noise makes the example less perfectly artificial.
    points += rng.normal(loc=0.0, scale=0.015, size=points.shape)
    return points


def transform_points(points: np.ndarray, angle_deg: float, tx: float, ty: float) -> np.ndarray:
    """Apply a 2D rigid transformation to row-vector points."""
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    translation = np.array([tx, ty], dtype=float)
    return points @ rotation.T + translation


def save_csv(path: Path, points: np.ndarray) -> None:
    """Save an N x 2 point array as CSV with x,y columns."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        writer.writerows(points)


class PointCloudApp:
    def __init__(self):
        self.rng = np.random.default_rng(7)
        self.source = make_asymmetric_cloud(self.rng)
        self.angle = 25.0
        self.tx = 1.5
        self.ty = 0.8

        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        plt.subplots_adjust(left=0.12, bottom=0.32)

        self.source_scatter = self.ax.scatter(
            self.source[:, 0], self.source[:, 1],
            s=9, label="Source cloud"
        )
        self.target = transform_points(self.source, self.angle, self.tx, self.ty)
        self.target_scatter = self.ax.scatter(
            self.target[:, 0], self.target[:, 1],
            s=9, label="Target cloud"
        )

        self.ax.set_title("2D point-cloud generator")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc="upper right")

        # Sliders
        ax_angle = self.fig.add_axes([0.15, 0.22, 0.70, 0.03])
        ax_tx = self.fig.add_axes([0.15, 0.16, 0.70, 0.03])
        ax_ty = self.fig.add_axes([0.15, 0.10, 0.70, 0.03])

        self.slider_angle = Slider(ax_angle, "Rotation (deg)", -180, 180, valinit=self.angle)
        self.slider_tx = Slider(ax_tx, "Translate X", -5, 5, valinit=self.tx)
        self.slider_ty = Slider(ax_ty, "Translate Y", -5, 5, valinit=self.ty)

        self.slider_angle.on_changed(self.update)
        self.slider_tx.on_changed(self.update)
        self.slider_ty.on_changed(self.update)

        # Buttons
        ax_new = self.fig.add_axes([0.15, 0.025, 0.18, 0.045])
        ax_save = self.fig.add_axes([0.38, 0.025, 0.18, 0.045])
        ax_reset = self.fig.add_axes([0.61, 0.025, 0.18, 0.045])

        self.button_new = Button(ax_new, "New shape")
        self.button_save = Button(ax_save, "Save clouds")
        self.button_reset = Button(ax_reset, "Reset transform")

        self.button_new.on_clicked(self.new_shape)
        self.button_save.on_clicked(self.save)
        self.button_reset.on_clicked(self.reset_transform)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.update(None)

    def update(self, _):
        self.angle = float(self.slider_angle.val)
        self.tx = float(self.slider_tx.val)
        self.ty = float(self.slider_ty.val)

        self.target = transform_points(self.source, self.angle, self.tx, self.ty)
        self.target_scatter.set_offsets(self.target)

        all_points = np.vstack([self.source, self.target])
        margin = 1.0
        self.ax.set_xlim(all_points[:, 0].min() - margin, all_points[:, 0].max() + margin)
        self.ax.set_ylim(all_points[:, 1].min() - margin, all_points[:, 1].max() + margin)
        self.fig.canvas.draw_idle()

    def new_shape(self, _):
        self.source = make_asymmetric_cloud(self.rng)
        self.source_scatter.set_offsets(self.source)
        self.update(None)

    def reset_transform(self, _):
        self.slider_angle.set_val(0.0)
        self.slider_tx.set_val(0.0)
        self.slider_ty.set_val(0.0)

    def save(self, _):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.target = transform_points(self.source, self.angle, self.tx, self.ty)

        save_csv(OUTPUT_DIR / "source.csv", self.source)
        save_csv(OUTPUT_DIR / "target.csv", self.target)

        angle = np.deg2rad(self.angle)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]], dtype=float)
        translation = np.array([self.tx, self.ty], dtype=float)

        with (OUTPUT_DIR / "ground_truth.txt").open("w", encoding="utf-8") as f:
            f.write("Ground-truth transform used to create target from source\n")
            f.write(f"angle_deg: {self.angle:.8f}\n")
            f.write(f"translation_x: {self.tx:.8f}\n")
            f.write(f"translation_y: {self.ty:.8f}\n")
            f.write("rotation_matrix:\n")
            np.savetxt(f, rotation, fmt="%.10f")
            f.write("translation_vector:\n")
            np.savetxt(f, translation[None, :], fmt="%.10f")

        print(f"Saved point clouds and ground truth to: {OUTPUT_DIR.resolve()}")

    def on_key(self, event):
        if event.key == "s":
            self.save(None)
        elif event.key == "n":
            self.new_shape(None)
        elif event.key == "r":
            self.reset_transform(None)

    def show(self):
        plt.show()


if __name__ == "__main__":
    PointCloudApp().show()
