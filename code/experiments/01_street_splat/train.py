"""Experiment 01, training: reconstruct a nuScenes scene as 3D Gaussians from its six cameras.

Self-supervised: the only training signal is the camera images (L1 + SSIM between render and photo); there are no
3D labels. LiDAR places the starting Gaussians. Moving objects and the car's own body are masked out of the loss.
Two geometric priors keep the reconstruction physical (without them, Gaussians pile up in front of the cameras
and the held-out views are covered by blur):
    - the space the car drove through is free: Gaussians inside it are deleted every 200 steps
    - no Gaussian may be larger than 15 m (sky Gaussians otherwise grow onto the road)
Every 10th image of each camera is never trained on. A fifth of those (validation) is scored every 5000 steps and
the checkpoint with the best validation PSNR is kept; the rest (test) is only used by evaluate.py.

Usage: python experiments/01_street_splat/train.py [--scene scene-0655 --steps 10000 --refine-stop 3000 --out DIR]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from streetsplat.model import MAX_SCALE, Exposure, create_params, psnr, render, setup_gsplat, ssim  # noqa: E402
from streetsplat.nusc import CAMERAS, Scene  # noqa: E402
from streetsplat.views import Views, ego_corridor, in_corridor, initial_points, sky_points  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene-0655")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "nuscenes"))
    ap.add_argument("--out", default=os.path.join(ROOT, "store", "runs", "01_street_splat"))
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--scale", type=int, default=2, help="image downscale factor (1600 x 900 / scale)")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    # Chosen on the validation images: splitting until step 15000 of 30000 grew 1.27 M Gaussians and reached
    # 19.9 dB; stopping at 3000 (708 k Gaussians, 10000 steps) reached 23.6 dB. Few, nearby viewpoints per
    # spot make extra Gaussians fit the training photos rather than the scene.
    ap.add_argument("--refine-stop", type=int, default=3000,
                    help="last step that splits, clones or prunes Gaussians")
    args = ap.parse_args()
    gsplat = setup_gsplat()
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import remove
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda"
    out = os.path.join(args.out, args.scene)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    scene = Scene.load(args.data, args.scene)
    views = Views(scene, scale=args.scale)
    train_ids = views.indices("train")
    pts, cols = initial_points(scene, views)
    ego = scene.ego_positions()
    centre = ego.mean(0)
    radius = float(np.linalg.norm(ego - centre, axis=1).max()) + 80.0
    sky, sky_col = sky_points(centre, radius)
    print(json.dumps({"images": len(views.split), "train": len(train_ids), "test": int((views.split == "test").sum()),
                      "lidar_points": len(pts), "sky_points": len(sky), "load_s": round(time.time() - t0)}),
          flush=True)

    params = create_params(np.concatenate([pts, sky]), np.concatenate([cols, sky_col]), args.sh_degree, device=device)
    cam_centres = np.array([np.linalg.inv(w)[:3, 3] for w in views.w2c.numpy()])
    scene_scale = float(np.linalg.norm(cam_centres - cam_centres.mean(0), axis=1).max()) * 1.1
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    optim = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    means_decay = 0.01 ** (1.0 / args.steps)  # position learning rate decays 100x over training
    exposure = Exposure(len(CAMERAS)).to(device)
    exp_opt = torch.optim.Adam(exposure.parameters(), lr=1e-3)
    refine_stop = args.refine_stop
    strategy = DefaultStrategy(refine_stop_iter=refine_stop, verbose=False)  # gsplat defaults otherwise
    strategy.check_sanity(params, optim)
    state = strategy.initialize_state(scene_scale=scene_scale)
    corridor = ego_corridor(scene, device=device)
    removed_in_corridor = 0

    monitor = views.indices("val")

    @torch.no_grad()
    def val_psnr():
        vals = []
        for j in monitor:
            g, v, Kj, wj, cj = views.get(j, device)
            r, _, _, _ = render(params, wj, Kj, views.W, views.H, args.sh_degree, depth=False)
            vals.append(psnr(exposure(r, cj).clamp(0, 1), g, v.float()))
        return float(np.mean(vals))

    def save(step, val):
        torch.save({"params": {k: v.detach() for k, v in params.items()}, "exposure": exposure.state_dict(),
                    "scene": args.scene, "scale": args.scale, "sh_degree": args.sh_degree, "steps": args.steps,
                    "saved_at_step": step, "val_psnr": val, "refine_stop": refine_stop, "sky_radius": radius, "centre": centre.tolist()},
                   os.path.join(out, "gaussians.pt"))

    best = -1.0
    log = open(os.path.join(out, "log.jsonl"), "w")
    for step in range(args.steps):
        i = int(rng.choice(train_ids))
        gt, valid, K, w2c, cam = views.get(i, device)
        sh = min(step // 1000, args.sh_degree)
        rgb, _, _, info = render(params, w2c, K, views.W, views.H, sh, depth=False)
        rgb = exposure(rgb, cam)
        m = valid.float()
        l1 = ((rgb - gt).abs().mean(-1) * m).sum() / m.sum()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(rgb, gt, m))
        strategy.step_pre_backward(params, optim, state, step, info)
        loss.backward()
        for o in optim.values():
            o.step()
            o.zero_grad(set_to_none=True)
        exp_opt.step()
        exp_opt.zero_grad(set_to_none=True)
        optim["means"].param_groups[0]["lr"] *= means_decay
        strategy.step_post_backward(params, optim, state, step, info, packed=True)  # gsplat renders packed by default
        with torch.no_grad():
            params["scales"].clamp_(max=float(np.log(MAX_SCALE)))
        if step % 200 == 0:
            bad = in_corridor(params["means"].detach(), corridor)
            if bad.any():
                removed_in_corridor += int(bad.sum())
                remove(params, optim, state, bad)
        if step % 500 == 0 or step == args.steps - 1:
            row = {"step": step, "loss": float(loss.detach()), "gaussians": int(params["means"].shape[0]),
                   "removed_in_corridor": removed_in_corridor,
                   "time": round(time.time() - t0)}
            if step % 5000 == 0 or step == args.steps - 1:
                row["val_psnr"] = val_psnr()
                if step > 0 and row["val_psnr"] > best:
                    best = row["val_psnr"]
                    save(step, best)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)

    print(f"done after {time.time() - t0:.0f} s; kept the checkpoint with validation PSNR {best:.2f} dB", flush=True)


if __name__ == "__main__":
    main()
