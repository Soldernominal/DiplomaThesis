
import open3d as o3d
import numpy as np

# Загружаем облака
source = o3d.io.read_point_cloud(
    "../generator/generated_clouds_3d/source.ply"
)
target = o3d.io.read_point_cloud(
    "../generator/generated_clouds_3d/target.ply"
)

print("Source:", len(source.points))
print("Target:", len(target.points))

# Раскрашиваем облака
source.paint_uniform_color([0.1, 0.4, 1.0])
target.paint_uniform_color([1.0, 0.4, 0.1])

# Координатные оси
axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=1.0,
    origin=[0, 0, 0]
)

# Создаём сетку в плоскости XY
def create_grid(size=5, step=0.5):
    points = []
    lines = []
    colors = []

    for i in np.arange(-size, size + step, step):
        # Линии параллельно X
        points.extend([[-size, i, 0], [size, i, 0]])
        lines.append([len(points) - 2, len(points) - 1])
        colors.append([0.5, 0.5, 0.5])

        # Линии параллельно Y
        points.extend([[i, -size, 0], [i, size, 0]])
        lines.append([len(points) - 2, len(points) - 1])
        colors.append([0.5, 0.5, 0.5])

    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(points)
    grid.lines = o3d.utility.Vector2iVector(lines)
    grid.colors = o3d.utility.Vector3dVector(colors)

    return grid

grid = create_grid()

# Обычный визуализатор Open3D
o3d.visualization.draw_geometries(
    [source, target, axis, grid],
    window_name="Source vs Target",
    width=1280,
    height=800
)
