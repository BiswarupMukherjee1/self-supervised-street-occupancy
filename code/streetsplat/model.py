"""3D Gaussian Splatting scene model, rendered with gsplat (Ye et al., 2024).

A scene is a set of Gaussians, each with a position, a 3D scale, a rotation (quaternion), an opacity and a colour
that depends on the viewing direction (spherical harmonics up to degree 3). gsplat projects every Gaussian to the
image, sorts them by depth in 16 x 16-pixel tiles and alpha-composites them front to back, on the GPU, with
gradients for all parameters.

gsplat compiles its CUDA code on first use. This machine has the CUDA 13 compiler while PyTorch is built for CUDA
12; `setup_gsplat` points the build at CUDA 13 and skips PyTorch's major-version check. The build was checked
against an independent PyTorch rasteriser (4,000 random Gaussians, antialiased mode): colours agree to 1e-5,
opacity and depth exactly.
"""
import math
import os

import torch
import torch.nn.functional as F

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "store")


def setup_gsplat():
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.4")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.abspath(os.path.join(STORE, "cache", "torch_extensions")))
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    import torch.utils.cpp_extension as ce
    ce._check_cuda_version = lambda *a, **k: None
    import gsplat
    return gsplat


SH_C0 = 0.28209479177387814


def knn_scale(points, k=3):
    """Mean distance of each point to its k nearest neighbours: the starting size of its Gaussian."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(points).query(points, k=k + 1)
    return d[:, 1:].mean(1)


def create_params(points, colors, sh_degree=3, init_opacity=0.1, device="cuda"):
    pts = torch.tensor(points, dtype=torch.float32, device=device)
    scale = torch.tensor(knn_scale(points), dtype=torch.float32, device=device).clamp(min=0.01, max=5.0)
    n = len(pts)
    sh0 = ((torch.tensor(colors, device=device) - 0.5) / SH_C0)[:, None, :]
    shN = torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, device=device)
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts),
        "scales": torch.nn.Parameter(torch.log(scale)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(F.normalize(torch.rand(n, 4, device=device) - 0.5, dim=1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), init_opacity, device=device))),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    })


NEAR_PLANE = 0.5  # metres: nothing real is this close to a roof camera, so closer Gaussians are not drawn
MAX_SCALE = 15.0  # metres: cap on a Gaussian's extent, so far-away (sky) Gaussians cannot grow onto the road


def render(params, w2c, K, width, height, sh_degree, depth=True, background=None):
    """Render one view. Returns rgb (H, W, 3), expected depth (H, W) or None, alpha (H, W), gsplat info."""
    from gsplat import rasterization
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    out, alpha, info = rasterization(
        params["means"], F.normalize(params["quats"], dim=1), torch.exp(params["scales"]),
        torch.sigmoid(params["opacities"]), colors, w2c[None], K[None], width, height, sh_degree=sh_degree,
        render_mode="RGB+ED" if depth else "RGB", backgrounds=background, near_plane=NEAR_PLANE)
    rgb = out[0, ..., :3]
    d = out[0, ..., 3] if depth else None
    return rgb, d, alpha[0, ..., 0], info


class Exposure(torch.nn.Module):
    """Per-camera colour correction (3 x 3 matrix and offset), identity at the start: the six cameras of the car
    do not share exposure or white balance, and without it the colour differences end up baked into the scene."""

    def __init__(self, n_cams):
        super().__init__()
        self.A = torch.nn.Parameter(torch.eye(3).repeat(n_cams, 1, 1))
        self.b = torch.nn.Parameter(torch.zeros(n_cams, 3))

    def forward(self, rgb, cam):
        return rgb @ self.A[cam].T + self.b[cam]


def ssim(a, b, mask=None, size=11, sigma=1.5):
    """SSIM between images (H, W, 3); with `mask` (H, W) the map is averaged over the selected pixels."""
    x, y = a.permute(2, 0, 1)[:, None], b.permute(2, 0, 1)[:, None]
    g = torch.arange(size, device=a.device, dtype=a.dtype) - (size - 1) / 2
    g = torch.exp(-g**2 / (2 * sigma**2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    p = size // 2
    mx, my = F.conv2d(x, w, padding=p), F.conv2d(y, w, padding=p)
    vx = F.conv2d(x * x, w, padding=p) - mx**2
    vy = F.conv2d(y * y, w, padding=p) - my**2
    cxy = F.conv2d(x * y, w, padding=p) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    s = s.mean(0)[0]
    return s.mean() if mask is None else (s * mask).sum() / mask.sum().clamp(min=1)


def psnr(a, b, mask=None):
    err = ((a - b) ** 2).mean(-1)
    mse = err.mean() if mask is None else (err * mask).sum() / mask.sum().clamp(min=1)
    return float(-10 * math.log10(max(float(mse), 1e-10)))
