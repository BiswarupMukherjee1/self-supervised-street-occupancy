"""Training views and initial points for reconstructing a nuScenes scene with Gaussians.

Views: every camera image of the scene, downscaled, with its intrinsics, world-to-camera matrix, camera index
and a mask of the pixels a static reconstruction should not try to explain:
    - dynamic objects (moving vehicles, people): their annotated 3D box, grown by 0.3 m, projected into the image
    - the car's own body, visible at the bottom of CAM_BACK
Every `test_every`-th image of each camera (in time order) is held out; one in five of those is a validation
image (used only to choose the checkpoint), the others are test images (used only for the reported numbers).

Initial points: the 41 keyframe LiDAR sweeps merged in the scene frame, thinned on a 0.15 m grid, without the
points inside dynamic boxes, and coloured from the camera images taken at the same instant. LiDAR is used only
to place the starting Gaussians; the reconstruction is then fitted to the images alone.
"""
from dataclasses import replace

import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw
from scipy.spatial import ConvexHull

from .nusc import CAMERAS, IMAGE_H, IMAGE_W, project

EGO_BODY_ROWS = {"CAM_BACK": 130}  # rows (of 900) at the bottom of the image showing the car itself


def dynamic_mask(scene, img, scale):
    """Boolean (H, W) at the downscaled size: True where a pixel must be ignored."""
    h, w = IMAGE_H // scale, IMAGE_W // scale
    canvas = PILImage.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    for box in scene.boxes_at(img.timestamp, only_dynamic=True):
        grown = replace(box, size=box.size + 0.6).corners()  # 0.3 m margin on every side
        uv, z = project(grown, img.K, img.cam_to_world)
        front = z > 0.3
        if front.sum() < 3:
            continue
        pts = uv[front] / scale
        if (pts[:, 0].max() < 0) or (pts[:, 0].min() > w) or (pts[:, 1].max() < 0) or (pts[:, 1].min() > h):
            continue
        try:
            hull = pts[ConvexHull(pts).vertices]
        except Exception:
            continue
        draw.polygon([tuple(p) for p in hull], fill=255)
    m = np.asarray(canvas) > 0
    rows = EGO_BODY_ROWS.get(img.camera, 0) // scale
    if rows:
        m[-rows:] = True
    return m


class Views:
    """All images of a scene kept in memory as uint8, with poses and masks."""

    def __init__(self, scene, scale=2, test_every=10):
        self.scale = scale
        self.H, self.W = IMAGE_H // scale, IMAGE_W // scale
        rgb, masks, Ks, w2cs, cams, split, times = [], [], [], [], [], [], []
        counter = {c: 0 for c in CAMERAS}
        for img in scene.images:
            im = PILImage.open(img.path).convert("RGB").resize((self.W, self.H), PILImage.BILINEAR)
            rgb.append(torch.from_numpy(np.asarray(im).copy()))
            masks.append(torch.from_numpy(dynamic_mask(scene, img, scale)))
            K = img.K.copy()
            K[:2] /= scale
            Ks.append(torch.tensor(K, dtype=torch.float32))
            w2cs.append(torch.tensor(np.linalg.inv(img.cam_to_world), dtype=torch.float32))
            cams.append(CAMERAS.index(img.camera))
            split.append("test" if counter[img.camera] % test_every == test_every // 2 else "train")
            counter[img.camera] += 1
            times.append(img.timestamp)
        self.rgb, self.mask = torch.stack(rgb), torch.stack(masks)
        self.K, self.w2c = torch.stack(Ks), torch.stack(w2cs)
        self.cam = torch.tensor(cams)
        self.split = np.array(split)
        held = np.nonzero(self.split == "test")[0]
        self.split[held[::5]] = "val"
        self.time = np.array(times)
        self.images = scene.images

    def indices(self, split):
        return np.nonzero(self.split == split)[0]

    def get(self, i, device):
        """Image (H, W, 3) float in [0, 1], valid-pixel mask (H, W), K, w2c, camera index."""
        return (self.rgb[i].to(device).float() / 255.0, ~self.mask[i].to(device), self.K[i].to(device),
                self.w2c[i].to(device), int(self.cam[i]))


def initial_points(scene, views, voxel=0.15, max_range=60.0):
    """LiDAR points (N, 3) and colours (N, 3) in [0, 1] to start the Gaussians from."""
    pts_all, col_all = [], []
    for k in range(len(scene.lidar)):
        pts, t = scene.lidar_world(k)
        ego = scene.lidar[k][2][:3, 3]
        pts = pts[np.linalg.norm(pts[:, :2] - ego[:2], axis=1) < max_range]
        keep = np.ones(len(pts), dtype=bool)
        for box in scene.boxes_at(t, only_dynamic=True):
            keep &= ~box.contains(pts, margin=0.3)
        pts = pts[keep]
        col = np.full((len(pts), 3), np.nan)
        for cam in CAMERAS:  # colour from the keyframe image of each camera nearest in time
            cand = [i for i, im in enumerate(views.images) if im.camera == cam and im.keyframe]
            i = min(cand, key=lambda i: abs(views.time[i] - t))
            uv, z = project(pts, views.K[i].numpy() * 1.0, np.linalg.inv(views.w2c[i].numpy()))
            ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < views.W) & (uv[:, 1] >= 0) & (uv[:, 1] < views.H)
            ok &= np.isnan(col[:, 0])
            u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
            col[ok] = views.rgb[i].numpy()[v, u] / 255.0
        col[np.isnan(col[:, 0])] = 0.5
        pts_all.append(pts)
        col_all.append(col)
    pts, col = np.concatenate(pts_all), np.concatenate(col_all)
    # thin on a voxel grid: one point (the first) per occupied voxel
    key = np.floor(pts / voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    return pts[first].astype(np.float32), col[first].astype(np.float32)


def sky_points(centre, radius, n=40000, seed=0):
    """Points on the upper half of a large sphere around the scene, standing in for the sky and far background,
    so that distant pixels are not explained by Gaussians floating close to the cameras."""
    g = np.random.default_rng(seed)
    d = g.normal(size=(n, 3))
    d[:, 2] = np.abs(d[:, 2]) * 0.6 + 0.02
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return (centre + radius * d).astype(np.float32), np.full((n, 3), 0.75, dtype=np.float32)


# The car's own path is free space: wherever the car drove, nothing else can have been (at the car's height).
CORRIDOR = {"x": (-1.2, 3.8), "y": (-1.1, 1.1), "z": (0.2, 2.5)}  # metres in the car frame (x forward, z up)


def ego_corridor(scene, every=3, device="cuda"):
    """World-to-car transforms (P, 4, 4) of the car poses along the drive (every `every`-th image)."""
    poses = np.stack([np.linalg.inv(im.ego_to_world) for im in scene.images[::every]])
    return torch.tensor(poses, dtype=torch.float32, device=device)


@torch.no_grad()
def in_corridor(means, world_to_car, chunk=32):
    """Boolean (N,): Gaussians whose centre lies inside the car's body box at some pose along the drive."""
    hit = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    lo = torch.tensor([CORRIDOR[a][0] for a in "xyz"], device=means.device)
    hi = torch.tensor([CORRIDOR[a][1] for a in "xyz"], device=means.device)
    for k in range(0, len(world_to_car), chunk):
        T = world_to_car[k:k + chunk]
        p = torch.einsum("pij,nj->pni", T[:, :3, :3], means) + T[:, None, :3, 3]
        hit |= ((p >= lo) & (p <= hi)).all(-1).any(0)
    return hit
