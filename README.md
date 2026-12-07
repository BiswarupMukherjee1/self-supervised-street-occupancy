# Street scene Gaussians and free / occupied / unknown space from car cameras (nuScenes)

A 3D Gaussian Splatting reconstruction of one nuScenes drive, fitted to the six camera streams only, and a
top-down map of free, occupied and unknown space around the car carved from it. No 3D labels are used; LiDAR and
the annotated boxes are kept aside to check the result.

![Front camera, the maps from the cameras now and over +-2 s, and the LiDAR reference](results/02_bev_occupancy/bev_frame.png)

From left to right: the front camera; the top-down map carved from the six cameras at this instant; the same from
the cameras of +-2 s; the same carving from the LiDAR sweep, for reference. White free, black occupied, grey
unknown. Annotated vehicles are outlined (blue parked, red moving); our car is green.

## Objective

Camera-based 3D occupancy is usually trained with dense 3D labels, which are expensive to make. The question here
is how far a self-supervised route gets: reconstruct the scene from the camera images alone, then ask the
reconstruction which space is free, which is occupied and which was never seen. Three experiments, numbered like
their folders:

- **00 Pose check** (`experiments/00_pose_check`): LiDAR points and annotated boxes projected into the six cameras,
  to make sure every camera pose used later is right.
- **01 Street reconstruction** (`experiments/01_street_splat`): the scene as 3D Gaussians, trained on the camera
  images, scored on images it never saw and against LiDAR depth.
- **02 Free / occupied / unknown map** (`experiments/02_bev_occupancy`): depth maps rendered from the Gaussians
  carve a grid around the car at every keyframe; the map is compared with the same carving from LiDAR and with
  the annotated vehicles.

## Data

nuScenes v1.0-mini (Caesar et al., 2020), scene `scene-0655`: a 20 s drive in Boston along a parking lot, 163 m,
110 annotated vehicles of which 9 move, and 7 pedestrians. 1,412 images from the 6 cameras at 12 Hz, used at
800 x 450, and 41 LiDAR keyframe sweeps at 2 Hz. One instant (six images, one LiDAR sweep, their poses) is in
`samples/keyframe_10/` for reference; the full dataset is not included (see How to reproduce).

nuScenes is published by Motional under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/),
for non-commercial use. The sample files are unchanged nuScenes files. The figures, videos and 3D files in
`results/` are derived from nuScenes (renders, reconstructions, maps) and are shared under the same licence.
This work is not endorsed by Motional.

## 00 Pose check

![LiDAR points and boxes projected into the six cameras](results/00_pose_check/pose_check.png)

Each camera image has its own pose: the car's pose at the instant the image was taken times the camera's mounting
on the car (`streetsplat/nusc.py`). LiDAR points (red near, green 40 m and further) and the annotated boxes (blue
parked, red moving) projected with these poses fall on the road, the walls and the vehicles in all six cameras.

## 01 Street reconstruction from the cameras

![Photos and renders of the six cameras at one instant](results/01_street_splat/surround.png)

Photos (masked pixels darkened) and renders of the six cameras at the middle of the drive.

**Method** (`experiments/01_street_splat/train.py`)

- *Start*: one Gaussian per LiDAR point, the 41 sweeps merged and thinned to 0.15 m, coloured from the images,
  plus a shell of points far away for the sky. LiDAR only places the starting Gaussians.
- *Training signal*: the images only. Each step renders one training image with gsplat and compares it with the
  photo (0.8 L1 + 0.2 (1 - SSIM)). 10,000 steps, about 11 minutes on one GPU.
- *Masks*: moving vehicles and people (their annotated 3D box, grown by 0.3 m, projected into the image) and the
  car's own body at the bottom of the back camera are left out of the loss. A static scene cannot explain them.
- *Per-camera colour correction*: a 3 x 3 matrix and an offset per camera, since the six cameras do not share
  exposure or white balance.
- *Two geometric priors*. The space the car drove through is free: every 200 steps, Gaussians whose centre lies
  inside the car's body at some pose along the drive are deleted. No Gaussian may exceed 15 m. Without these, the
  first run grew Gaussians right in front of the cameras that fitted the training photos and covered the held-out
  views in blur (15.4 dB on held-out images).
- *Densification*: gsplat's default split / clone / prune schedule, stopped at step 3,000. Densifying until step
  15,000 of a 30,000-step run gave 1.27 M Gaussians and 19.9 dB on the validation images, against 708 k and
  23.6 dB here. With few, nearby viewpoints of each spot, extra Gaussians fit the training photos rather than the
  scene.

**Evaluation** (`experiments/01_street_splat/evaluate.py`). Every 10th image of each camera is never trained on
(142 images). 29 of them, the validation images, chose the checkpoint and the settings above; the other 113, the
test images, are used only for the numbers below.

| test images (113) | value |
|---|---|
| PSNR / SSIM over the static pixels | 24.2 dB / 0.81 |
| PSNR, front and back cameras | 26.3 / 26.8 dB |
| PSNR, the four side cameras | 22.3 - 23.8 dB |
| rendered depth vs LiDAR, mean relative error (1-60 m, 17 test keyframe images) | 0.24 (0.37 for the starting Gaussians) |
| rendered depth vs LiDAR, median error | 1.24 m (1.46 m for the starting Gaussians) |

LiDAR never enters the loss, so the depth comparison is an independent check of the geometry: fitting the photos
made the geometry better than the LiDAR-placed start, not worse. All numbers are in
`results/01_street_splat/metrics.json`.

Videos: [`replay.mp4`](results/01_street_splat/replay.mp4), the front camera through the drive (photo, render,
rendered depth); [`drone.mp4`](results/01_street_splat/drone.mp4), a virtual camera 3 m above and 8 m behind the
car, a viewpoint no camera had. Parts no camera saw, such as the tops of cars, are smeared.

3D file: [`scene.ply`](results/01_street_splat/scene.ply) (14 MB), the trained Gaussians cropped to the street
(30 m on each side of the drive, up to 8 m high; 208,674 of 708,248 Gaussians, base colour only). It opens in a
splat viewer such as SuperSplat (https://superspl.at/editor, drag the file onto the page; it stays on your
computer). The full checkpoint (167 MB) is above GitHub's file size limit and is not included.

## 02 Free, occupied and unknown space around the car

**Method** (`streetsplat/occupancy.py`, `experiments/02_bev_occupancy/run.py`)

- *Grid*: in the car's frame at one keyframe, x and y from -40 to 40 m, z from -1 to 3 m, cells of 0.4 m (the
  extent and cell size of Occ3D-nuScenes in x and y).
- *Carving*: the Gaussians of experiment 01 are rendered as depth maps into the cameras (400 x 225). For each cell
  and each depth map, a cell in front of the depth is crossed (free evidence), a cell within a margin of the depth
  is hit (occupied evidence; margin 0.4 m or 5 % of the depth), and a cell behind it or outside the image gives no
  evidence.
- *Fusion*: the log-odds update of OctoMap with its default values (hit +0.85, crossing -0.41). A cell is
  occupied if the sum is positive, free if negative, unknown if nothing observed it.
- *Top-down map*: occupied if any cell 0.6-3 m above the road is occupied; free if every cell 0.6-1.4 m (the
  height of cars and people) is observed free; unknown otherwise.
- *Three variants*, which differ only in the cameras used: the six cameras at this instant; the cameras of every
  keyframe within +-1 s; within +-2 s (offline, as one would build training targets).

**Checks**, on data the method never used: LiDAR carved the same way at each keyframe (each return is a hit, the
ray before it is free), and the footprints of the annotated vehicles that LiDAR also hits (807 parked and 72 moving
vehicle sightings over the 41 keyframes). As a control for the vehicle numbers: the share of cells LiDAR sees as
empty that the map calls occupied.

| over 41 keyframes | cameras now | cameras +-1 s | cameras +-2 s |
|---|---|---|---|
| map unknown | 68 % | 50 % | 42 % |
| parked vehicles: footprint occupied / called free | 33 % / 3 % | 61 % / 3 % | 70 % / 4 % |
| moving vehicles: footprint occupied / called free | 32 % / 30 % | 53 % / 32 % | 59 % / 33 % |
| control: cells LiDAR sees empty, called occupied | 18 % | 28 % | 29 % |
| occupied cells vs LiDAR: recall / precision | 0.88 / 0.29 | 0.94 / 0.28 | 0.95 / 0.30 |

For comparison, one LiDAR sweep observes 15 % of the map (85 % unknown). Numbers in
`results/02_bev_occupancy/metrics.json`; the whole drive in [`bev.mp4`](results/02_bev_occupancy/bev.mp4);
the occupied cells of keyframe 20 (cameras of +-2 s) in 3D, coloured by height, in
[`occupancy_3d.ply`](results/02_bev_occupancy/occupancy_3d.ply), for the same viewer.

What the table shows:

- More time removes unknown space (68 % to 42 %) and fills in parked vehicles (33 % to 70 % of the footprint
  occupied), while almost none of a parked vehicle is ever called free (3-4 %).
- Moving vehicles are masked out of the reconstruction, so their footprint is often called free (30-33 %), ten
  times more than for parked ones. A static reconstruction cannot represent them; they need their own treatment.
- The map over-reports obstacles: recall against LiDAR is high (0.88-0.95), precision low (about 0.3), and 18-29 %
  of the cells LiDAR sees empty are called occupied. The likely cause is error in the rendered depth: a depth
  that is too short puts a hit in front of the true surface. This was not measured separately.

## Limitations

- One scene of nuScenes-mini and one training seed: the numbers describe this drive, not a benchmark.
- The map comes from a per-scene reconstruction fitted offline; it is not a network that predicts occupancy from
  new images. Its natural use is as a self-supervised training target for such a network.
- Moving objects are not reconstructed, as the table shows.
- The depth margin, the fusion values and the height bands were set once and not tuned.

## Where the settings are

| setting | where |
|---|---|
| training steps, end of densification | `experiments/01_street_splat/train.py`: `--steps`, `--refine-stop` |
| free-space prior along the drive | `streetsplat/views.py`: `CORRIDOR` |
| largest Gaussian, near plane | `streetsplat/model.py`: `MAX_SCALE`, `NEAR_PLANE` |
| masks of moving objects | `streetsplat/views.py`: `dynamic_mask` (0.3 m margin) |
| grid extent and cell size, height bands | `streetsplat/occupancy.py`: `RANGE`, `CELL`, `OBSTACLE_Z`, `FREE_BAND_Z` |
| fusion values, depth margin | `streetsplat/occupancy.py`: `L_HIT`, `L_MISS`; `carve_depth` |
| time windows | `experiments/02_bev_occupancy/run.py`: `WINDOWS` |

## How to reproduce

Python 3.13 with PyTorch 2.14 and gsplat 1.5.3 (`pip install -r requirements.txt`) and one NVIDIA GPU. Put
nuScenes v1.0-mini in `data/nuscenes/` (the folders `samples/`, `sweeps/` and `v1.0-mini/`). Then, from `code/`:

```
python experiments/00_pose_check/run.py
python experiments/01_street_splat/train.py        # writes store/runs/01_street_splat/
python experiments/01_street_splat/evaluate.py
python experiments/02_bev_occupancy/run.py
```

gsplat compiles its CUDA code on first use. The machine used here has the CUDA 13 compiler and a PyTorch built for
CUDA 12; `setup_gsplat` in `streetsplat/model.py` handles that case and says how the build was checked.

## Repository layout

```
code/
  streetsplat/
    nusc.py          reads one nuScenes scene: posed images, LiDAR sweeps, boxes (moving or parked)
    views.py         training images and masks, starting points, the free-space prior along the drive
    model.py         Gaussian parameters, rendering with gsplat, per-camera colour correction, SSIM / PSNR
    occupancy.py     free / occupied / unknown carving from depth maps or from LiDAR, top-down map
    export.py        .ply files for splat viewers
  experiments/
    00_pose_check/run.py
    01_street_splat/train.py, evaluate.py
    02_bev_occupancy/run.py
results/             figures, videos, 3D files and metrics.json of each experiment
samples/keyframe_10/ six camera images, one LiDAR sweep and their poses, for reference
```

The carving step is the same idea as the free-space check in my
[multi-camera 3D video call project](https://github.com/BiswarupMukherjee1/loss-resilient-splat-telepresence),
applied here to a street scene.

## References

- H. Caesar et al., nuScenes: A multimodal dataset for autonomous driving, CVPR 2020.
- B. Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023.
- V. Ye et al., gsplat: An Open-Source Library for Gaussian Splatting, 2024.
- A. Hornung et al., OctoMap: An efficient probabilistic 3D mapping framework based on octrees, Autonomous Robots
  2013.
- X. Tian et al., Occ3D: A Large-Scale 3D Occupancy Prediction Benchmark for Autonomous Driving, NeurIPS 2023.
