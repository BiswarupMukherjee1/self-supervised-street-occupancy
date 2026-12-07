"""Free / occupied / unknown voxels around the car, from depth maps (no labels).

Grid: in the car's frame at one instant (x forward, y left, z up, z = 0 on the ground), x and y in [-40, 40] m and
z in [-1, 3] m, cells of 0.4 m (the extent and cell size of the Occ3D-nuScenes benchmark in x and y).

For every cell centre and every depth map (a camera with a pose and a depth per pixel):
    projects outside the image or behind the camera      -> no evidence
    in front of the depth by more than a margin           -> free (the ray crossed it)
    within the margin of the depth                        -> occupied (the surface is there)
    behind the depth by more than the margin              -> no evidence (hidden)
The margin grows with distance (0.4 m, or 5 % of the depth if larger), since depth from images gets less certain
further away. Fusion over depth maps is the usual log-odds occupancy update with the default values of OctoMap
(Hornung et al., 2013): every hit adds log(0.7/0.3) = 0.85, every crossing adds log(0.4/0.6) = -0.41; the cell is
occupied if the sum is positive, free if negative, unknown if no map says anything. A cell crossed by more than
about twice as many rays as hit it is therefore free. (Giving priority to hits instead lets every error of the
rendered depth leave an obstacle behind, and the map fills up as more cameras are added.)

The same carving runs on LiDAR as a reference: each LiDAR return is a hit, and the cells along its ray before the
hit are free. LiDAR is never used to build the camera-based grid; it is only compared with it.
"""
import numpy as np
import torch

FREE, OCCUPIED, UNKNOWN = 0, 1, 2
RANGE, CELL, Z_MIN, Z_MAX = 40.0, 0.4, -1.0, 3.0
OBSTACLE_Z = 0.5  # BEV obstacle layer: the cells whose centre is above this, i.e. from 0.6 m to 3 m above the road
FREE_BAND_Z = 1.4  # a BEV cell is free only if all its obstacle cells below this height are observed free


def grid_centres(device):
    """Cell centres (X, Y, Z, 3) in the car frame and the grid shape."""
    xs = torch.arange(-RANGE + CELL / 2, RANGE, CELL, device=device)
    zs = torch.arange(Z_MIN + CELL / 2, Z_MAX, CELL, device=device)
    g = torch.stack(torch.meshgrid(xs, xs, zs, indexing="ij"), -1)
    return g, g.shape[:3]


def to_world(points, ego_to_world):
    E = torch.as_tensor(ego_to_world, dtype=torch.float32, device=points.device)
    return points @ E[:3, :3].T + E[:3, 3]


def carve_depth(centres_world, depth_maps):
    """Labels (N,) from depth maps given as (K (3, 3), w2c (4, 4), depth (H, W)) tensors."""
    n_free = torch.zeros(len(centres_world), device=centres_world.device)
    n_occ = torch.zeros_like(n_free)
    for K, w2c, depth in depth_maps:
        pc = centres_world @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        uv = pc @ K.T
        u = torch.floor(uv[:, 0] / z.clamp(min=1e-3)).long()
        v = torch.floor(uv[:, 1] / z.clamp(min=1e-3)).long()
        h, w = depth.shape
        inside = (z > 0.5) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = depth[v.clamp(0, h - 1), u.clamp(0, w - 1)]
        margin = torch.maximum(torch.full_like(d, CELL), 0.05 * d)
        n_free += (inside & (z < d - margin)).float()
        n_occ += (inside & ((z - d).abs() <= margin)).float()
    return fuse(n_free, n_occ)


L_HIT, L_MISS = float(np.log(0.7 / 0.3)), float(np.log(0.4 / 0.6))


def fuse(n_free, n_occ):
    """Log-odds fusion of hit and crossing counts (OctoMap defaults)."""
    label = torch.full(n_free.shape, UNKNOWN, dtype=torch.long, device=n_free.device)
    seen = (n_free + n_occ) > 0
    logodds = n_occ * L_HIT + n_free * L_MISS
    label[seen & (logodds <= 0)] = FREE
    label[seen & (logodds > 0)] = OCCUPIED
    return label


def carve_lidar(points_ego, sensor_ego, shape, step=0.2):
    """Label grid from one LiDAR sweep given in the car frame: hits occupied, the ray before each hit free."""
    dev = points_ego.device
    n_free = torch.zeros(shape, device=dev)
    n_occ = torch.zeros(shape, device=dev)
    lo = torch.tensor([-RANGE, -RANGE, Z_MIN], device=dev)
    dims = torch.tensor(shape, device=dev)

    def add(target, pts):
        idx = torch.floor((pts - lo) / CELL).long()
        ok = ((idx >= 0) & (idx < dims)).all(1)
        idx = idx[ok]
        target.index_put_((idx[:, 0], idx[:, 1], idx[:, 2]), torch.ones(len(idx), device=dev), accumulate=True)

    add(n_occ, points_ego)
    # Free: the cells each ray crosses before its hit, counted once per ray (the ray is sampled every `step` m,
    # finer than a cell, so a cell would otherwise be counted two or more times by the same ray).
    ray = points_ego - sensor_ego
    length = ray.norm(dim=1, keepdim=True)
    unit = ray / length
    nx, ny, nz = shape
    crossed = []
    for s in torch.arange(0.0, float(length.max()), step, device=dev):
        before = (length[:, 0] - s) > CELL  # stop one cell before the hit
        if not before.any():
            break
        rid = torch.nonzero(before)[:, 0]
        idx = torch.floor((sensor_ego + unit[rid] * s - lo) / CELL).long()
        ok = ((idx >= 0) & (idx < dims)).all(1)
        cell = (idx[ok, 0] * ny + idx[ok, 1]) * nz + idx[ok, 2]
        crossed.append(rid[ok] * (nx * ny * nz) + cell)
    if crossed:
        cell = torch.unique(torch.cat(crossed)) % (nx * ny * nz)
        n_free.view(-1).index_put_((cell,), torch.ones(len(cell), device=dev), accumulate=True)
    return fuse(n_free.reshape(-1), n_occ.reshape(-1)).reshape(shape)


def bev(labels, zs):
    """Top-down map (X, Y) of the obstacle layer (cells 0.6-3 m above the ground): occupied if any of its cells is
    occupied, else free if every cell from 0.6 to 1.4 m (the height of cars and people) is observed free, else
    unknown. The upper cells are not required to be free: the sensors, 1.6-1.8 m above the road, rarely look up
    through them; and air above a parked car must not make its footprint free."""
    layer = labels[..., zs > OBSTACLE_Z]
    band = labels[..., (zs > OBSTACLE_Z) & (zs < FREE_BAND_Z)]
    out = torch.full(layer.shape[:2], UNKNOWN, dtype=torch.long, device=labels.device)
    out[(band == FREE).all(-1)] = FREE
    out[(layer == OCCUPIED).any(-1)] = OCCUPIED
    return out


def footprint_cells(box_corners_ego):
    """Boolean BEV mask (X, Y) of the cells whose centre lies inside a box footprint (4, 2) in the car frame."""
    from matplotlib.path import Path
    xs = np.arange(-RANGE + CELL / 2, RANGE, CELL)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    return Path(box_corners_ego).contains_points(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(gx.shape)
