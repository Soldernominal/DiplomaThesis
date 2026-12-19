"""Minimal 3D point-cloud dataset generator for registration experiments.

Install: python -m pip install numpy matplotlib
Run:     python point_cloud_generator_3d.py

Outputs (in generated_clouds_3d/): source.ply, target.ply, ground_truth.txt,
source.npy, target.npy, metadata.json. The transform maps SOURCE -> TARGET.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

OUT = Path('generated_clouds_3d')


def sample_box_surface(rng, center, size, n):
    """Uniformly sample the six faces of an axis-aligned box."""
    c = np.asarray(center, float)
    sx, sy, sz = np.asarray(size, float)
    areas = np.array([sy*sz, sy*sz, sx*sz, sx*sz, sx*sy, sx*sy])
    face = rng.choice(6, n, p=areas/areas.sum())
    p = rng.random((n, 3)) - 0.5
    p[:, 0] *= sx; p[:, 1] *= sy; p[:, 2] *= sz
    # Pin one coordinate to a face.
    for i, (axis, sign) in enumerate([(0,-1),(0,1),(1,-1),(1,1),(2,-1),(2,1)]):
        mask = face == i
        p[mask, axis] = sign * np.array([sx, sy, sz])[axis] / 2
    return p + c


def make_cloud(seed=12, n=5000):
    rng = np.random.default_rng(seed)
    # Asymmetric scene: floor slab plus three differently sized objects.
    parts = [
        sample_box_surface(rng, (0, 0, -0.08), (6.0, 4.0, 0.16), int(n*0.42)),
        sample_box_surface(rng, (-1.55, -0.75, 0.65), (0.8, 0.9, 1.3), int(n*0.22)),
        sample_box_surface(rng, (1.25, -0.65, 0.42), (1.1, 0.65, 0.84), int(n*0.20)),
        sample_box_surface(rng, (0.65, 1.25, 0.95), (0.55, 0.75, 1.9), n - int(n*0.42)-int(n*0.22)-int(n*0.20)),
    ]
    return np.vstack(parts)


def make_transform(rx_deg=7, ry_deg=-11, rz_deg=24, translation=(0.65, -0.35, 0.28)):
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
    Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
    T = np.eye(4); T[:3,:3] = Rz @ Ry @ Rx; T[:3,3] = translation
    return T


def write_ply(path, points):
    with path.open('w', encoding='ascii') as f:
        f.write('ply\nformat ascii 1.0\n')
        f.write(f'element vertex {len(points)}\n')
        f.write('property float x\nproperty float y\nproperty float z\nend_header\n')
        np.savetxt(f, points, fmt='%.6f %.6f %.6f')


def plot_clouds(source, target, path):
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(*source.T, s=1, label='Source', alpha=.65)
    #ax.scatter(*target.T, s=1, label='Target', alpha=.65)
    ax.set(title='Synthetic 3D point clouds before registration', xlabel='X', ylabel='Y', zlabel='Z')
    ax.legend(); ax.set_box_aspect((1.5, 1, .7)); fig.tight_layout()
    fig.savefig(path, dpi=180); plt.show()


def main():
    OUT.mkdir(exist_ok=True)
    source = make_cloud()
    gt = make_transform()
    target = source @ gt[:3,:3].T + gt[:3,3]
    np.save(OUT/'source.npy', source); np.save(OUT/'target.npy', target)
    write_ply(OUT/'source.ply', source); write_ply(OUT/'target.ply', target)
    np.savetxt(OUT/'ground_truth.txt', gt, fmt='%.10f',
               header='4x4 homogeneous transform mapping SOURCE to TARGET')
    (OUT/'metadata.json').write_text(json.dumps({
        'description': 'Synthetic asymmetric 3D scene; target is a rigidly transformed copy of source.',
        'number_of_points_source': int(len(source)),
        'number_of_points_target': int(len(target)),
        'rotation_degrees_xyz': [7, -11, 24],
        'translation_xyz': [0.65, -0.35, 0.28],
        'measurement_noise': False,
        'partial_overlap': False,
        'transform_direction': 'source_to_target'
    }, indent=2), encoding='utf-8')
    print(f'Generated {len(source)} points in each cloud.')
    print(f'Files saved to: {OUT.resolve()}')
    print('Ground truth (source -> target):\n', gt)
    #plot_clouds(source, target, OUT/'preview.png')

if __name__ == '__main__':
    main()
