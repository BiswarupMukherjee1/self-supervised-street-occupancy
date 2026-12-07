"""Experiment 01, evaluation and showcase of the street-scene Gaussians.

Writes into results/01_street_splat/:
    metrics.json      image quality on the held-out images (never trained on): PSNR and SSIM over the static
                      pixels, LPIPS over the whole image; depth of the rendered scene against LiDAR (which never
                      enters the training loss) on held-out keyframe images, for the trained Gaussians and for
                      the starting Gaussians placed at LiDAR points
    replay.mp4        the front camera driving through the scene: photo | render | rendered depth
    drone.mp4         a chase viewpoint 3 m above and 8 m behind the car, which no camera ever occupied
    surround.png      one instant, all six cameras: photo above, render below
    scene.ply         the Gaussians for a splat viewer, cropped to the street (see export_ply)

Usage: python experiments/01_street_splat/evaluate.py [--scene scene-0655]
"""
import argparse
import json
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from streetsplat.export import write_ply  # noqa: E402
from streetsplat.model import Exposure, create_params, psnr, render, setup_gsplat, ssim  # noqa: E402
from streetsplat.nusc import CAMERAS, Scene, project  # noqa: E402
from streetsplat.views import Views, initial_points, sky_points  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def load(path, device):
    ck = torch.load(path, map_location=device)
    params = {k: v.to(device) for k, v in ck["params"].items()}
    exposure = Exposure(len(CAMERAS)).to(device)
    exposure.load_state_dict(ck["exposure"])
    return params, exposure, ck


# Chase camera: the car's cameras are about 1.6 m above the road; 3 m up and 8 m behind is a viewpoint none of them
# had, but close enough to the recorded views that the reconstruction is trustworthy there. Higher up (8 m) the
# tops of cars and trees, which no camera saw, become smeared Gaussians.
DRONE_UP, DRONE_BACK = 3.0, 8.0


def colour_depth(d, near=2.0, far=80.0):
    """Depth map (H, W) in metres -> RGB uint8 on a log scale, near = bright yellow, far = dark purple."""
    import matplotlib
    inv = 1.0 - (d.clamp(near, far).log() - np.log(near)) / (np.log(far) - np.log(near))
    return (matplotlib.colormaps["magma"](inv.cpu().numpy())[..., :3] * 255).astype(np.uint8)


def to_u8(img):
    return (img.clamp(0, 1).detach().cpu().numpy() * 255).round().astype(np.uint8)


def caption(img, text, size=16):
    im = PILImage.fromarray(img)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, size)
    w = d.textlength(text, font=font)
    d.rectangle([4, 4, 12 + w, 10 + size], fill=(0, 0, 0))
    d.text((8, 5), text, fill=(255, 255, 255), font=font)
    return np.asarray(im)


def even(img):
    """Crop to even height and width (the H.264 encoder needs them)."""
    return img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]


def look_at(eye, target):
    """World-to-camera (4, 4) for a camera at `eye` looking at `target`, z up in the world."""
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    w2c = np.eye(4)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ eye
    return torch.tensor(w2c, dtype=torch.float32)


@torch.no_grad()
def lidar_depth_error(params, exposure, scene, views, ids, sh, device):
    """Rendered depth against LiDAR points projected into keyframe images. Points of dynamic objects excluded."""
    errs, rels = [], []
    for i in ids:
        img = views.images[i]
        k = int(np.argmin([abs(t - img.timestamp) for _, t, _ in scene.lidar]))
        pts, t = scene.lidar_world(k)
        for box in scene.boxes_at(t, only_dynamic=True):
            pts = pts[~box.contains(pts, margin=0.3)]
        K = views.K[i].numpy()
        uv, z = project(pts, K, np.linalg.inv(views.w2c[i].numpy()))
        ok = (z > 1) & (z < 60) & (uv[:, 0] >= 0) & (uv[:, 0] < views.W) & (uv[:, 1] >= 0) & (uv[:, 1] < views.H)
        u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
        valid = ~views.mask[i].numpy()[v, u]
        u, v, z = u[valid], v[valid], z[ok][valid]
        _, gt_mask, Kt, w2c, _ = views.get(i, device)
        _, d, _, _ = render(params, w2c, Kt, views.W, views.H, sh)
        pred = d[torch.tensor(v, device=device), torch.tensor(u, device=device)].cpu().numpy()
        errs.append(np.abs(pred - z))
        rels.append(np.abs(pred - z) / z)
    e, r = np.concatenate(errs), np.concatenate(rels)
    return {"points": int(len(e)), "abs_rel": float(r.mean()), "median_abs_m": float(np.median(e)),
            "within_1m": float((e < 1.0).mean()), "within_10pct": float((r < 0.1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene-0655")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "nuscenes"))
    ap.add_argument("--run", default=os.path.join(ROOT, "store", "runs", "01_street_splat"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "01_street_splat"))
    ap.add_argument("--ply-only", action="store_true", help="only write scene.ply")
    args = ap.parse_args()
    setup_gsplat()
    import lpips
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    params, exposure, ck = load(os.path.join(args.run, args.scene, "gaussians.pt"), device)
    sh = ck["sh_degree"]
    scene = Scene.load(args.data, args.scene)
    if args.ply_only:
        return export_ply(params, ck, scene, args.out, device)
    views = Views(scene, scale=ck["scale"])
    test = views.indices("test")
    lp = lpips.LPIPS(net="alex", verbose=False).to(device)

    # --- image quality at held-out images
    rows = []
    with torch.no_grad():
        for i in test:
            gt, valid, K, w2c, cam = views.get(i, device)
            rgb, _, _, _ = render(params, w2c, K, views.W, views.H, sh, depth=False)
            rgb = exposure(rgb, cam).clamp(0, 1)
            m = valid.float()
            rows.append({"camera": CAMERAS[cam], "psnr": psnr(rgb, gt, m), "ssim": float(ssim(rgb, gt, m)),
                         "lpips": float(lp(rgb.permute(2, 0, 1)[None] * 2 - 1, gt.permute(2, 0, 1)[None] * 2 - 1))})
    quality = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "lpips")}
    per_cam = {c: {k: float(np.mean([r[k] for r in rows if r["camera"] == c])) for k in ("psnr", "ssim")}
               for c in CAMERAS}

    # --- geometry against LiDAR on held-out keyframe images, trained vs starting Gaussians
    key_test = [i for i in test if views.images[i].keyframe]
    depth_trained = lidar_depth_error(params, exposure, scene, views, key_test, sh, device)
    pts, cols = initial_points(scene, views)
    sky, sky_col = sky_points(np.array(ck["centre"]), ck["sky_radius"])
    init = {k: v.detach() for k, v in create_params(np.concatenate([pts, sky]), np.concatenate([cols, sky_col]),
                                                     sh, device=device).items()}
    depth_init = lidar_depth_error(init, exposure, scene, views, key_test, 0, device)
    del init
    metrics = {"scene": args.scene, "gaussians": int(params["means"].shape[0]), "train_steps": ck["steps"],
               "checkpoint_step": ck.get("saved_at_step"), "validation_psnr": ck.get("val_psnr"),
               "image_size": [views.W, views.H], "held_out_images": len(test), "quality_held_out": quality,
               "quality_per_camera": per_cam, "keyframe_images_for_depth": len(key_test),
               "depth_vs_lidar": {"trained": depth_trained, "start (Gaussians at LiDAR points)": depth_init}}
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    print(json.dumps(metrics, indent=1), flush=True)

    with torch.no_grad():
        # --- replay of the front camera
        front = [i for i in range(len(views.images)) if views.images[i].camera == "CAM_FRONT"]
        frames = []
        for i in front:
            gt, _, K, w2c, cam = views.get(i, device)
            rgb, d, _, _ = render(params, w2c, K, views.W, views.H, sh)
            rgb = exposure(rgb, cam)
            tag = "training frame" if views.split[i] == "train" else "held-out frame"
            row = np.concatenate([caption(to_u8(gt), f"camera photo ({tag})"), caption(to_u8(rgb), "Gaussian render"),
                                  caption(colour_depth(d), "rendered depth (bright = near)")], 1)
            frames.append(even(row[::2, ::2] if row.shape[1] > 2000 else row))
        imageio.mimwrite(os.path.join(args.out, "replay.mp4"), frames, fps=12, codec="libx264", quality=7,
                         macro_block_size=1)

        # --- drone view following the car
        ego = scene.ego_positions()
        ts = np.array([t for _, t, _ in scene.lidar], dtype=np.float64)
        tt = np.linspace(ts[0], ts[-1], 240)
        path = np.stack([np.interp(tt, ts, ego[:, j]) for j in range(3)], 1)
        K = views.K[0].clone().to(device)
        frames = []
        for k in range(len(path)):
            a, b = path[max(k - 6, 0)], path[min(k + 6, len(path) - 1)]
            heading = b - a
            heading[2] = 0
            heading = heading / max(np.linalg.norm(heading), 1e-6)
            eye = path[k] - DRONE_BACK * heading + np.array([0, 0, DRONE_UP])
            w2c = look_at(eye, path[k] + 10 * heading).to(device)
            rgb, d, _, _ = render(params, w2c, K, views.W, views.H, sh)
            frames.append(even(np.concatenate([caption(to_u8(rgb), f"virtual camera {DRONE_UP:g} m up, {DRONE_BACK:g} m behind the car"),
                                          caption(colour_depth(d), "its depth (bright = near)")], 1)[::2, ::2]))
        imageio.mimwrite(os.path.join(args.out, "drone.mp4"), frames, fps=24, codec="libx264", quality=7,
                         macro_block_size=1)

        # --- one instant, six cameras
        mid = views.time[len(views.time) // 2]
        top, bottom = [], []
        for c in CAMERAS:
            i = min((j for j in range(len(views.images)) if views.images[j].camera == c),
                    key=lambda j: abs(views.time[j] - mid))
            gt, valid, K, w2c, cam = views.get(i, device)
            rgb, _, _, _ = render(params, w2c, K, views.W, views.H, sh, depth=False)
            g = to_u8(gt)
            g[~valid.cpu().numpy()] = (g[~valid.cpu().numpy()] * 0.4).astype(np.uint8)  # masked = darkened
            top.append(caption(g, f"{c} photo"))
            bottom.append(caption(to_u8(exposure(rgb, cam)), "render"))
        grid = np.concatenate([np.concatenate(top[:3], 1), np.concatenate(bottom[:3], 1),
                               np.concatenate(top[3:], 1), np.concatenate(bottom[3:], 1)], 0)
        PILImage.fromarray(grid).resize((grid.shape[1] // 2, grid.shape[0] // 2)).save(
            os.path.join(args.out, "surround.png"))

    export_ply(params, ck, scene, args.out, device)


# Display crop for the splat viewer (no number depends on it). Seen from outside, as one orbits it in a viewer, the
# full scene is hidden under the sky shell and under large Gaussians above the street that no camera constrains
# from above. The crop keeps what the cameras saw well: the street corridor and its sides.
PLY_CORRIDOR_M, PLY_MAX_HEIGHT_M, PLY_MIN_OPACITY, PLY_MAX_SCALE_M = 30.0, 8.0, 0.2, 2.0


def export_ply(params, ck, scene, out, device):
    centre = torch.tensor(ck["centre"], device=device, dtype=torch.float32)
    means = params["means"]
    path = torch.tensor(scene.ego_positions(), device=device, dtype=torch.float32)
    d = torch.cdist(means[:, :2], path[:, :2])
    nearest = d.argmin(1)
    height = means[:, 2] - path[nearest, 2]   # above the road under the car
    keep = ((d.min(1).values < PLY_CORRIDOR_M) & (height > -1.0) & (height < PLY_MAX_HEIGHT_M)
            & (torch.sigmoid(params["opacities"]) > PLY_MIN_OPACITY)
            & (params["scales"].exp().max(1).values < PLY_MAX_SCALE_M))
    write_ply(os.path.join(out, "scene.ply"), means[keep] - centre, params["quats"][keep],
              params["scales"][keep], params["opacities"][keep], params["sh0"][keep])
    print(f"scene.ply: {int(keep.sum())} of {len(means)} Gaussians", flush=True)


if __name__ == "__main__":
    main()
