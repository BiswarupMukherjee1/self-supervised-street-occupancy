"""Write Gaussians in the PLY layout of 3D Gaussian Splatting, readable by splat viewers (e.g. SuperSplat).

Viewers are built around scenes trained on COLMAP poses, whose world has y pointing down. The nuScenes scene frame
has z up, so the scene is rotated by +90 degrees about x (z up -> y down) before writing. A rotation of the scene
would also rotate the view-dependent colour (spherical harmonics of degree >= 1); rather than rotate those, only
the base colour (degree 0) is written, which is what a viewer shows in any case for most of the scene. The
higher-order fields (f_rest_*) are left out altogether, which makes the file four times smaller; splat viewers
treat a file without them as a degree-0 scene.
"""
import numpy as np
import torch
import torch.nn.functional as F

Q_ZUP_TO_YDOWN = torch.tensor([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])  # +90 deg about x
R_ZUP_TO_YDOWN = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def write_ply(path, means, quats, log_scales, opacity_logits, sh0, rotate_zup=True):
    """means (N, 3), quats (N, 4) wxyz, log_scales (N, 3), opacity_logits (N,), sh0 (N, 1, 3) or (N, 3)."""
    from plyfile import PlyData, PlyElement
    means, quats = means.detach().float().cpu(), F.normalize(quats.detach().float().cpu(), dim=1)
    if rotate_zup:
        means = means @ R_ZUP_TO_YDOWN.T
        quats = quat_mul(Q_ZUP_TO_YDOWN.expand_as(quats), quats)
    f = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    arr = np.zeros(len(means), dtype=[(k, "f4") for k in names])
    for i, k in enumerate("xyz"):
        arr[k] = f(means)[:, i]
    dc = f(sh0).reshape(-1, 3)
    for i in range(3):
        arr[f"f_dc_{i}"] = dc[:, i]
        arr[f"scale_{i}"] = f(log_scales)[:, i]
    arr["opacity"] = f(opacity_logits)
    for i in range(4):
        arr[f"rot_{i}"] = f(quats)[:, i]
    PlyData([PlyElement.describe(arr, "vertex")]).write(path)
