"""Experiment 00: are the poses right? LiDAR points and annotated boxes projected into the six cameras.

Everything later relies on the camera poses (car pose x camera-on-car pose) and on the box annotations. If they
are right, the LiDAR rings fall on the road, the walls and the cars, and every box sits on its vehicle. Points
are coloured by distance (red near, green 40 m and further); boxes are blue for parked and red for moving objects.

Output: results/00_pose_check/pose_check.png (one LiDAR keyframe, the six cameras).
Usage: python experiments/00_pose_check/run.py [--scene scene-0655 --keyframe 10]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from streetsplat.nusc import CAMERAS, IMAGE_H, IMAGE_W, Scene, project  # noqa: E402

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scene-0655")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "nuscenes"))
    ap.add_argument("--keyframe", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "00_pose_check"))
    args = ap.parse_args()
    scene = Scene.load(args.data, args.scene)
    pts, t = scene.lidar_world(args.keyframe)
    tiles = []
    for cam in CAMERAS:
        im = min((i for i in scene.images if i.camera == cam and i.keyframe), key=lambda i: abs(i.timestamp - t))
        img = Image.open(im.path).convert("RGB")
        draw = ImageDraw.Draw(img)
        uv, z = project(pts, im.K, im.cam_to_world)
        ok = (z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < IMAGE_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMAGE_H)
        for (u, v), d in zip(uv[ok], z[ok]):
            c = int(255 * min(d, 40) / 40)
            draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(255 - c, c, 60))
        for box in scene.boxes_at(im.timestamp):
            cu, cz = project(box.corners(), im.K, im.cam_to_world)
            if (cz > 1).all():
                for a, b in EDGES:
                    draw.line([tuple(cu[a]), tuple(cu[b])], fill=(255, 0, 0) if box.dynamic else (0, 120, 255),
                              width=3)
        tiles.append(np.asarray(img.resize((IMAGE_W // 3, IMAGE_H // 3))))
    grid = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:], 1)], 0)
    os.makedirs(args.out, exist_ok=True)
    Image.fromarray(grid).save(os.path.join(args.out, "pose_check.png"))
    print("written", os.path.join(args.out, "pose_check.png"))


if __name__ == "__main__":
    main()
