import open3d as o3d

# Загружаем облака
source = o3d.io.read_point_cloud("generated_clouds_3d/source.ply")
target = o3d.io.read_point_cloud("generated_clouds_3d/target.ply")

# Проверяем количество точек
print("Source:", len(source.points))
print("Target:", len(target.points))

# Раскрашиваем облака
source.paint_uniform_color([0.1, 0.4, 1.0])  # Синий
target.paint_uniform_color([1.0, 0.4, 0.1])  # Оранжевый

# Координатные оси в начале координат
axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=1.0,
    origin=[0, 0, 0]
)

# Показываем оба облака
o3d.visualization.draw_geometries(
    [source, target, axis],
    window_name="Source vs Target",
    width=1280,
    height=800
)