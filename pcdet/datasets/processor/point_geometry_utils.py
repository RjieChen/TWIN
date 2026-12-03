"""
Optional point-wise geometry channels (local density, kNN normals) for lidar encoders.
Kept separate from PointFeatureEncoder to avoid bloating the class.
"""
import numpy as np


def compute_voxel_point_density(points_xyz, point_cloud_range, voxel_size, use_log1p=True):
    """
    Per-point count of neighbors sharing the same quantization cell (voxel occupancy).

    Args:
        points_xyz: (N, 3)
        point_cloud_range: (6,) xmin,ymin,zmin,xmax,ymax,zmax
        voxel_size: (3,) meters
        use_log1p: if True, apply log1p for smoother dynamic range

    Returns:
        (N, 1) float32
    """
    pc_range = np.asarray(point_cloud_range, dtype=np.float32)
    vs = np.asarray(voxel_size, dtype=np.float32)
    grid_size = np.floor((pc_range[3:6] - pc_range[0:3]) / vs).astype(np.int64)
    grid_size = np.maximum(grid_size, 1)

    gi = np.floor((points_xyz - pc_range[0:3]) / vs).astype(np.int64)
    gi = np.clip(gi, np.zeros(3, dtype=np.int64), grid_size - 1)

    key = gi[:, 0] * (grid_size[1] * grid_size[2]) + gi[:, 1] * grid_size[2] + gi[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    dens = cnt[inv].astype(np.float32)[:, None]
    if use_log1p:
        dens = np.log1p(dens)
    return dens


def compute_knn_normals(points_xyz, knn=20, flip_to_positive_z=True):
    """
    PCA normals from kNN covariance (smallest eigenvector). Vectorized over points.

    Args:
        points_xyz: (N, 3) float32/float64
        knn: number of neighbors including self
        flip_to_positive_z: automotive prior — normals mostly point "up" in lidar frame

    Returns:
        (N, 3) float32 unit normals
    """
    from scipy.spatial import cKDTree

    xyz = np.asarray(points_xyz, dtype=np.float64)
    n = xyz.shape[0]
    k = int(min(max(knn, 3), n))
    tree = cKDTree(xyz)
    try:
        _, idx = tree.query(xyz, k=k, workers=-1)
    except TypeError:
        _, idx = tree.query(xyz, k=k)

    if idx.ndim == 1:
        idx = idx[:, None]

    neigh = xyz[idx]
    mean = neigh.mean(axis=1, keepdims=True)
    centered = neigh - mean
    cov = np.einsum('nki,nkj->nij', centered, centered) / max(k - 1, 1)
    w, v = np.linalg.eigh(cov)
    normals = v[:, :, 0].astype(np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    normals = normals / norms
    if flip_to_positive_z:
        flip = normals[:, 2:3] < 0
        normals = np.where(flip, -normals, normals)
    return normals
