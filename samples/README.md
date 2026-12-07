# Sample of the input data

One instant of `scene-0655`: LiDAR keyframe 10 and, for each of the six cameras, the keyframe image closest in
time. This is the instant of `results/00_pose_check/pose_check.png`. The files are unchanged nuScenes files
(names as in the dataset); `poses.json` adds the poses computed by `code/streetsplat/nusc.py`:

- `cameras.<name>.K`: intrinsics for the full 1600 x 900 image
- `cameras.<name>.cam_to_world`: 4 x 4, camera axes x right, y down, z forward
- `lidar.lidar_to_world`: 4 x 4; the `.pcd.bin` file holds float32 x 5 per point (x, y, z, intensity, ring
  index) in the sensor frame

World here means the scene frame: global nuScenes coordinates minus the car's first position, in metres, z up.
With numpy only, LiDAR points into the front camera:

```python
import json, numpy as np
d = "samples/keyframe_10/"
meta = json.load(open(d + "poses.json"))
lid = meta["lidar"]
pts = np.fromfile(d + lid["file"], dtype=np.float32).reshape(-1, 5)[:, :3]
pts = pts @ np.array(lid["lidar_to_world"])[:3, :3].T + np.array(lid["lidar_to_world"])[:3, 3]  # to scene frame
cam = meta["cameras"]["CAM_FRONT"]
w2c = np.linalg.inv(np.array(cam["cam_to_world"]))
pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
front = pc[:, 2] > 1
uv = (pc[front] @ np.array(cam["K"]).T)[:, :2] / pc[front, 2:3]
inside = (uv[:, 0] >= 0) & (uv[:, 0] < 1600) & (uv[:, 1] >= 0) & (uv[:, 1] < 900)
print(len(pts), "points,", int(inside.sum()), "inside the front image")   # 34752 points, 2786 inside
```

The sample is for reference only; the experiments need the whole of nuScenes v1.0-mini.

Source: nuScenes (Motional), https://www.nuscenes.org, licensed under CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial use only.
