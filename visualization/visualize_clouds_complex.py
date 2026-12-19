
import open3d as o3d
import numpy as np

source = o3d.io.read_point_cloud(
    "../generator/generated_clouds_3d/source.ply"
)
target = o3d.io.read_point_cloud(
    "../generator/generated_clouds_3d/target.ply"
)

print("Source:", len(source.points))
print("Target:", len(target.points))

source.paint_uniform_color([0.1, 0.4, 1.0])
target.paint_uniform_color([1.0, 0.4, 0.1])

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=1.0,
    origin=[0, 0, 0]
)

def create_grid(size=5, step=0.5):
    points = []
    lines = []
    colors = []

    for i in np.arange(-size, size + step / 2, step):
        points.extend([[-size, i, 0], [size, i, 0]])
        lines.append([len(points) - 2, len(points) - 1])
        colors.append([0.5, 0.5, 0.5])

        points.extend([[i, -size, 0], [i, size, 0]])
        lines.append([len(points) - 2, len(points) - 1])
        colors.append([0.5, 0.5, 0.5])

    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(points)
    grid.lines = o3d.utility.Vector2iVector(lines)
    grid.colors = o3d.utility.Vector3dVector(colors)

    return grid

grid = create_grid()

# Создаём визуализатор
o3d.visualization.gui.Application.instance.initialize()
vis = o3d.visualization.O3DVisualizer(
    "Source vs Target", 1280, 800
)

vis.show_settings = True

vis.add_geometry("Source", source)
vis.add_geometry("Target", target)
vis.add_geometry("Coordinate axes", axis)
vis.add_geometry("Grid", grid)

# Добавляем числовые подписи
for i in np.arange(-5, 5.5, 0.5):
    if abs(i) < 1e-8:
        label = "0"
    else:
        label = f"{i:.1f}"

    # Подписи вдоль X
    vis.add_3d_label(
        np.array([i, -5.15, 0]),
        label
    )

    # Подписи вдоль Y
    vis.add_3d_label(
        np.array([-5.15, i, 0]),
        label
    )

# Обозначения осей
vis.add_3d_label(np.array([1.2, 0, 0]), "X")
vis.add_3d_label(np.array([0, 1.2, 0]), "Y")
vis.add_3d_label(np.array([0, 0, 1.2]), "Z")
o3d.visualization.gui.Application.instance.add_window(vis)
o3d.visualization.gui.Application.instance.run()
