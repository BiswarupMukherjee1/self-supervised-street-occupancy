"""A small reader for one nuScenes scene: posed camera images, LiDAR sweeps and annotated boxes.

nuScenes stores, for every sensor reading (`sample_data`), the sensor's pose on the car (`calibrated_sensor`,
sensor -> ego) and the car's pose in the city map at that instant (`ego_pose`, ego -> global). A camera image
taken at time t therefore has its own camera-to-world transform

    cam_to_world = ego_to_global(t) @ cam_to_ego

so the six cameras, which fire at slightly different instants, are each posed exactly. All positions here are
expressed in a scene frame: global coordinates minus the car's first position (metres, z up), which keeps the
numbers small enough for float32.

Boxes are annotated at the 2 Hz keyframes only; for in-between frames an object's box is interpolated linearly
between its two neighbouring annotations. An object is called dynamic if it moves more than 1 m over the scene
or if it is a person or an animal (they are never still enough for a static reconstruction).
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT")
IMAGE_W, IMAGE_H = 1600, 900


def quat_to_matrix(q):
    """nuScenes quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rigid(rotation_q, translation):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(rotation_q)
    T[:3, 3] = translation
    return T


@dataclass
class Image:
    path: str
    camera: str
    timestamp: int        # microseconds
    keyframe: bool
    K: np.ndarray         # (3, 3) for the full 1600 x 900 image
    cam_to_world: np.ndarray  # (4, 4), camera axes: x right, y down, z forward
    ego_to_world: np.ndarray  # (4, 4), the car's pose when the image was taken


@dataclass
class Box:
    instance: str
    category: str
    center: np.ndarray    # (3,) scene frame
    size: np.ndarray      # (3,) width, length, height in metres
    yaw: float            # rotation about z
    dynamic: bool

    def corners(self):
        """(8, 3) corners in the scene frame."""
        w, l, h = self.size
        x = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
        y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
        z = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * h / 2
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return (R @ np.stack([x, y, z])).T + self.center

    FOOTPRINT = [2, 3, 7, 6]  # the four bottom corners of `corners`, in order around the box

    def footprint(self):
        """(4, 2) ground-plane corners in the scene frame, in order around the box."""
        return self.corners()[self.FOOTPRINT, :2]

    def contains(self, pts, margin=0.0):
        """Boolean mask of the points (N, 3) inside the box grown by `margin` metres."""
        c, s = np.cos(-self.yaw), np.sin(-self.yaw)
        d = pts - self.center
        lx = c * d[:, 0] - s * d[:, 1]
        ly = s * d[:, 0] + c * d[:, 1]
        w, l, h = self.size
        return ((np.abs(lx) <= l / 2 + margin) & (np.abs(ly) <= w / 2 + margin)
                & (np.abs(d[:, 2]) <= h / 2 + margin))


@dataclass
class Scene:
    name: str
    root: str
    origin: np.ndarray
    images: list = field(default_factory=list)
    lidar: list = field(default_factory=list)       # (path, timestamp, lidar_to_world) of keyframe sweeps
    ego: list = field(default_factory=list)         # ego_to_world (4, 4) at each keyframe sweep (z = 0 on the ground)
    tracks: dict = field(default_factory=dict)      # instance -> list of (timestamp, Box)

    # ---------------------------------------------------------------- loading
    @staticmethod
    def load(root, name, version="v1.0-mini"):
        tab = lambda n: json.load(open(os.path.join(root, version, f"{n}.json")))  # noqa: E731
        scene = next(s for s in tab("scene") if s["name"] == name)
        samples = {s["token"]: s for s in tab("sample") if s["scene_token"] == scene["token"]}
        calib = {c["token"]: c for c in tab("calibrated_sensor")}
        sensor = {s["token"]: s["channel"] for s in tab("sensor")}
        poses = {p["token"]: p for p in tab("ego_pose")}
        data = [d for d in tab("sample_data") if d["sample_token"] in samples]
        first = min((d for d in data if d["is_key_frame"]), key=lambda d: d["timestamp"])
        origin = np.array(poses[first["ego_pose_token"]]["translation"], dtype=np.float64)
        sc = Scene(name, root, origin)

        def ego_to_world(d):
            ep = poses[d["ego_pose_token"]]
            E = rigid(ep["rotation"], ep["translation"])
            E[:3, 3] -= origin
            return E

        def to_world(d):
            cs = calib[d["calibrated_sensor_token"]]
            return ego_to_world(d) @ rigid(cs["rotation"], cs["translation"]), cs

        for d in sorted(data, key=lambda d: d["timestamp"]):
            channel = sensor[calib[d["calibrated_sensor_token"]]["sensor_token"]]
            if channel in CAMERAS and os.path.exists(os.path.join(root, d["filename"])):
                T, cs = to_world(d)
                sc.images.append(Image(os.path.join(root, d["filename"]), channel, d["timestamp"],
                                       d["is_key_frame"], np.array(cs["camera_intrinsic"]), T, ego_to_world(d)))
            elif channel == "LIDAR_TOP" and d["is_key_frame"]:
                T, _ = to_world(d)
                sc.lidar.append((os.path.join(root, d["filename"]), d["timestamp"], T))
                sc.ego.append(ego_to_world(d))

        cats = {c["token"]: c["name"] for c in tab("category")}
        inst_cat = {i["token"]: cats[i["category_token"]] for i in tab("instance")}
        stamp = {t: s["timestamp"] for t, s in samples.items()}
        raw = {}
        for a in tab("sample_annotation"):
            if a["sample_token"] in samples:
                raw.setdefault(a["instance_token"], []).append(a)
        for inst, anns in raw.items():
            anns.sort(key=lambda a: stamp[a["sample_token"]])
            pos = np.array([a["translation"] for a in anns])
            cat = inst_cat[inst]
            moving = np.linalg.norm(np.ptp(pos[:, :2], axis=0)) > 1.0
            dynamic = bool(moving or cat.startswith("human") or cat.startswith("animal"))
            track = []
            for a in anns:
                R = quat_to_matrix(a["rotation"])
                yaw = float(np.arctan2(R[1, 0], R[0, 0]))
                track.append((stamp[a["sample_token"]], Box(inst, cat, np.array(a["translation"]) - origin,
                                                           np.array(a["size"]), yaw, dynamic)))
            sc.tracks[inst] = track
        return sc

    # ---------------------------------------------------------------- queries
    def boxes_at(self, t, only_dynamic=False, max_gap_us=600_000):
        """Boxes at time t (microseconds), interpolated between annotations. A track is used only while t lies
        within its annotated span (plus `max_gap_us` at both ends, where the nearest box is held)."""
        out = []
        for track in self.tracks.values():
            if only_dynamic and not track[0][1].dynamic:
                continue
            times = [s for s, _ in track]
            if t < times[0] - max_gap_us or t > times[-1] + max_gap_us:
                continue
            if t <= times[0]:
                out.append(track[0][1])
                continue
            if t >= times[-1]:
                out.append(track[-1][1])
                continue
            i = int(np.searchsorted(times, t)) - 1
            (t0, a), (t1, b) = track[i], track[i + 1]
            u = (t - t0) / max(t1 - t0, 1)
            dyaw = (b.yaw - a.yaw + np.pi) % (2 * np.pi) - np.pi
            out.append(Box(a.instance, a.category, (1 - u) * a.center + u * b.center, a.size, a.yaw + u * dyaw,
                           a.dynamic))
        return out

    @staticmethod
    def read_lidar(path):
        """LiDAR points (N, 3) in the sensor frame."""
        return np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)

    def lidar_world(self, index, min_range=2.5):
        """Keyframe sweep `index` in the scene frame (points closer than `min_range` m, the car itself, dropped)."""
        path, t, T = self.lidar[index]
        p = self.read_lidar(path)
        p = p[np.linalg.norm(p[:, :2], axis=1) > min_range]
        return p @ T[:3, :3].T + T[:3, 3], t

    def ego_positions(self):
        """Car positions (N, 3) at the LiDAR keyframes, in the scene frame."""
        return np.array([E[:3, 3] for E in self.ego])


def project(points, K, cam_to_world):
    """World points (N, 3) -> pixels (N, 2) and depth along the optical axis (N,)."""
    w2c = np.linalg.inv(cam_to_world)
    pc = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z
