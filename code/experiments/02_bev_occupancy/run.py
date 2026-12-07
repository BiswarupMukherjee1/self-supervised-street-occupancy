"""Experiment 02: a free / occupied / unknown map around the car, from the Gaussians of experiment 01, without labels.

At every keyframe the trained Gaussians are rendered as depth maps into the car's six cameras, and the depth maps
carve a 3D grid around the car (space carving, streetsplat/occupancy.py). Three variants differ
only in which cameras are used:
    now      the six cameras at this instant
    +-1 s    the six cameras at every keyframe from 1 s before to 1 s after (offline, as for building labels)
    +-2 s    from 2 s before to 2 s after
Checks against data the method never used:
    LiDAR    the same carving from the LiDAR sweep at that instant: agreement on cells both observe
    boxes    annotated vehicles: is the footprint of a parked / a moving vehicle found occupied, or called free?
Outputs in results/02_bev_occupancy/: metrics.json, bev.mp4 (front camera and the maps over the drive),
bev_frame.png, occupancy_3d.ply (one instant, occupied cells coloured by height, for a splat viewer).

Usage: python experiments/02_bev_occupancy/run.py [--scene scene-0655]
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
from streetsplat import occupancy as occ  # noqa: E402
from streetsplat.export import write_ply  # noqa: E402
from streetsplat.model import render, setup_gsplat  # noqa: E402
from streetsplat.nusc import CAMERAS, Scene  # noqa: E402
from streetsplat.views import Views  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
WINDOWS = {"now": 0, "+-1 s": 2, "+-2 s": 4}  # keyframes on each side (2 per second)
DEPTH_SCALE = 2  # depth maps rendered at half the training resolution (400 x 225)
FOUND_SHARE = 0.25  # a vehicle counts as found if at least this share of its footprint is occupied


def keyframe_images(views, scene):
    """For every LiDAR keyframe, the index of the image of each camera closest in time."""
    out = []
    for _, t, _ in scene.lidar:
        row = []
        for c in CAMERAS:
            cand = [i for i, im in enumerate(views.images) if im.camera == c and im.keyframe]
            row.append(min(cand, key=lambda i: abs(views.time[i] - t)))
        out.append(row)
    return out


@torch.no_grad()
def depth_maps(params, views, ids, sh, device):
    maps = {}
    for i in sorted({i for row in ids for i in row}):
        K = views.K[i].to(device).clone()
        K[:2] /= DEPTH_SCALE
        w2c = views.w2c[i].to(device)
        _, d, _, _ = render(params, w2c, K, views.W // DEPTH_SCALE, views.H // DEPTH_SCALE, sh)
        maps[i] = (K, w2c, d)
    return maps


def ego_inverse(E):
    Ei = np.linalg.inv(E)
    return Ei[:3, :3], Ei[:3, 3]


def box_in_ego(box, E):
    """Footprint corners (4, 2) of a box in the car frame."""
    R, t = ego_inverse(E)
    return (box.corners()[box.FOOTPRINT] @ R.T + t)[:, :2]


def draw_bev(bev, boxes_ego, title, scale=3):
    """BEV labels (X, Y) -> RGB image, x (forward) up, y (left) to the left; boxes: list of (corners, dynamic)."""
    palette = np.array([[248, 248, 248], [30, 30, 30], [165, 165, 165]], dtype=np.uint8)
    img = palette[bev.cpu().numpy()]              # [x, y]
    img = img[::-1, ::-1]                         # row 0 = far ahead, column 0 = far left
    img = np.repeat(np.repeat(img, scale, 0), scale, 1)
    im = PILImage.fromarray(np.ascontiguousarray(img))
    d = ImageDraw.Draw(im)
    n = bev.shape[0]

    def px(p):
        i = (p[:, 0] + occ.RANGE) / occ.CELL
        j = (p[:, 1] + occ.RANGE) / occ.CELL
        return [((n - j[k]) * scale, (n - i[k]) * scale) for k in range(len(p))]

    for corners, dynamic in boxes_ego:
        d.polygon(px(corners), outline=(220, 30, 30) if dynamic else (40, 110, 230), width=2)
    car = np.array([[2.5, 0.95], [2.5, -0.95], [-1.0, -0.95], [-1.0, 0.95]])
    d.polygon(px(car), fill=(0, 170, 90))
    font = ImageFont.truetype(FONT, 15)
    tw = d.textlength(title, font=font)
    d.rectangle([4, 4, 12 + tw, 24], fill=(255, 255, 255))
    d.text((8, 5), title, fill=(0, 0, 0), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene-0655")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "nuscenes"))
    ap.add_argument("--run", default=os.path.join(ROOT, "store", "runs", "01_street_splat"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "02_bev_occupancy"))
    ap.add_argument("--ply-keyframe", type=int, default=20)
    args = ap.parse_args()
    setup_gsplat()
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    ck = torch.load(os.path.join(args.run, args.scene, "gaussians.pt"), map_location=device)
    params, sh = ck["params"], ck["sh_degree"]
    scene = Scene.load(args.data, args.scene)
    views = Views(scene, scale=ck["scale"])
    kf = keyframe_images(views, scene)
    maps = depth_maps(params, views, kf, sh, device)
    centres, shape = occ.grid_centres(device)
    zs = centres[0, 0, :, 2]
    flat = centres.reshape(-1, 3)

    stats = {v: [] for v in WINDOWS}
    frames = []
    for k, E in enumerate(scene.ego):
        world = occ.to_world(flat, E)
        bevs = {}
        for name, half in WINDOWS.items():
            ids = [i for kk in range(max(0, k - half), min(len(kf), k + half + 1)) for i in kf[kk]]
            labels = occ.carve_depth(world, [maps[i] for i in ids]).reshape(shape)
            bevs[name] = occ.bev(labels, zs)
            if name == "+-2 s" and k == args.ply_keyframe:
                ply_labels = labels
        # LiDAR reference in the car frame
        pts, t = scene.lidar_world(k)
        R, tr = ego_inverse(E)
        pts_ego = torch.tensor(pts @ R.T + tr, dtype=torch.float32, device=device)
        sensor = torch.tensor(R @ scene.lidar[k][2][:3, 3] + tr, dtype=torch.float32, device=device)
        lidar_bev = occ.bev(occ.carve_lidar(pts_ego, sensor, shape), zs)
        boxes = [(box_in_ego(b, E), b) for b in scene.boxes_at(t) if b.category.startswith("vehicle")]
        boxes = [(c, b) for c, b in boxes if np.abs(c).max() < occ.RANGE]
        for name, b in bevs.items():
            both = (b != occ.UNKNOWN) & (lidar_bev != occ.UNKNOWN)
            po, lo = (b == occ.OCCUPIED) & both, (lidar_bev == occ.OCCUPIED) & both
            row = {"unknown": float((b == occ.UNKNOWN).float().mean()),
                   "lidar_unknown": float((lidar_bev == occ.UNKNOWN).float().mean()),
                   "tp": int((po & lo).sum()), "fp": int((po & ~lo).sum()), "fn": int((~po & lo).sum()),
                   "free_agree": float(((b == occ.FREE) & (lidar_bev == occ.FREE)).sum() /
                                       ((lidar_bev == occ.FREE) & both).sum().clamp(min=1)),
                   # control for the vehicle check: how often a cell LiDAR sees as empty is called occupied
                   "lidar_free_called_occupied": float(((b == occ.OCCUPIED) & (lidar_bev == occ.FREE)).sum() /
                                                       (lidar_bev == occ.FREE).sum().clamp(min=1)),
                   "vehicles": []}
            for corners, box in boxes:
                fp = torch.tensor(occ.footprint_cells(corners), device=device)
                if fp.sum() == 0 or not (lidar_bev[fp] == occ.OCCUPIED).any():
                    continue  # not seen by LiDAR either: occluded or too far
                cells = b[fp]
                row["vehicles"].append({"dynamic": box.dynamic,
                                        "occupied": float((cells == occ.OCCUPIED).float().mean()),
                                        "free": float((cells == occ.FREE).float().mean())})
            stats[name].append(row)
        front = views.rgb[kf[k][CAMERAS.index("CAM_FRONT")]].numpy()
        draw = [(c, b.dynamic) for c, b in boxes]
        tiles = [draw_bev(bevs["now"], draw, "cameras now"), draw_bev(bevs["+-2 s"], draw, "cameras +-2 s"),
                 draw_bev(lidar_bev, draw, "LiDAR (reference)")]
        h = tiles[0].shape[0]
        fr = np.asarray(PILImage.fromarray(front).resize((int(front.shape[1] * h / front.shape[0]), h)))
        frames.append(np.concatenate([fr] + tiles, 1))

    summary = {}
    for name, rows in stats.items():
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
        veh = [v for r in rows for v in r["vehicles"]]
        s = {"unknown_share": float(np.mean([r["unknown"] for r in rows])),
             "lidar_unknown_share": float(np.mean([r["lidar_unknown"] for r in rows])),
             "occupied_vs_lidar": {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                                   "iou": tp / max(tp + fp + fn, 1)},
             "free_agreement_with_lidar": float(np.mean([r["free_agree"] for r in rows])),
             "lidar_free_cells_called_occupied": float(np.mean([r["lidar_free_called_occupied"] for r in rows]))}
        for kind, dyn in (("parked_vehicles", False), ("moving_vehicles", True)):
            vv = [v for v in veh if v["dynamic"] == dyn]
            s[kind] = {"count": len(vv),
                       "found": float(np.mean([v["occupied"] >= FOUND_SHARE for v in vv])) if vv else None,
                       "footprint_called_free": float(np.mean([v["free"] for v in vv])) if vv else None,
                       "footprint_called_occupied": float(np.mean([v["occupied"] for v in vv])) if vv else None}
        summary[name] = s
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump({"scene": args.scene, "keyframes": len(scene.ego), "cell_m": occ.CELL, "range_m": occ.RANGE,
                   "obstacle_height_m": occ.OBSTACLE_Z, "found_if_occupied_share": FOUND_SHARE,
                   "results": summary}, fh, indent=1)
    print(json.dumps(summary, indent=1))

    def even(a):
        return a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2]

    imageio.mimwrite(os.path.join(args.out, "bev.mp4"), [even(f) for f in frames], fps=2, codec="libx264",
                     quality=8, macro_block_size=1)
    imageio.imwrite(os.path.join(args.out, "bev_frame.png"), frames[args.ply_keyframe])

    # 3D occupancy of one instant as small Gaussians, coloured by height (the usual way occupancy is shown)
    import matplotlib
    sel = ply_labels.reshape(-1) == occ.OCCUPIED
    pts = flat[sel]
    colour = torch.tensor(matplotlib.colormaps["viridis"](((pts[:, 2] - occ.Z_MIN) / (occ.Z_MAX - occ.Z_MIN))
                                                          .clamp(0, 1).cpu().numpy())[:, :3], device=device)
    n = len(pts)
    write_ply(os.path.join(args.out, "occupancy_3d.ply"), pts,
              torch.tensor([[1.0, 0, 0, 0]], device=device).repeat(n, 1),
              torch.full((n, 3), float(np.log(occ.CELL * 0.4)), device=device),
              torch.full((n,), 4.0, device=device), (colour.float() - 0.5) / 0.28209479177387814)


if __name__ == "__main__":
    main()
