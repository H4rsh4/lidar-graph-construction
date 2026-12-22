"""Read a KITTI raw drive (continuous 10 Hz camera + Velodyne) and its ground-truth tracks.

A raw drive is laid out as::

    <root>/<date>/calib_cam_to_cam.txt, calib_velo_to_cam.txt
    <root>/<date>/<date>_drive_<NNNN>_sync/image_02/data/<frame:010d>.png
    <root>/<date>/<date>_drive_<NNNN>_sync/velodyne_points/data/<frame:010d>.bin
    <root>/<date>/<date>_drive_<NNNN>_sync/tracklet_labels.xml

Tracklet boxes live in the Velodyne frame: ``(tx, ty, tz)`` is the centre of the box's bottom face
and ``rz`` its yaw about the vertical axis. Objects are cut out into the same z-up box frame the
classifiers were trained on (origin at the box centre, +X along the box length).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Tracklet occlusion / truncation codes (KITTI raw devkit)
OCCLUSION_NAMES = {-1: "unset", 0: "visible", 1: "partly occluded", 2: "fully occluded"}


@dataclass
class Track:
    track_id: int
    cls: str
    h: float
    w: float
    l: float
    first_frame: int
    poses: np.ndarray  # (n, 6): tx, ty, tz, rx, ry, rz in the Velodyne frame
    occlusion: np.ndarray  # (n,)
    truncation: np.ndarray  # (n,)

    def pose_at(self, frame: int):
        i = frame - self.first_frame
        return self.poses[i] if 0 <= i < len(self.poses) else None


@dataclass
class FrameObject:
    """One tracked object in one frame."""
    track_id: int
    cls: str
    centre: np.ndarray  # box centre, Velodyne frame
    yaw: float
    size: tuple[float, float, float]  # l, w, h
    occlusion: int
    truncation: int
    points: np.ndarray = field(repr=False)  # box-frame points (metres)
    elevation: np.ndarray = field(repr=False)  # sensor elevation angle of each point (deg)

    @property
    def range_m(self) -> float:
        return float(np.hypot(self.centre[0], self.centre[1]))


def read_tracklets(path: str | Path) -> list[Track]:
    root = ET.parse(path).getroot().find("tracklets")
    tracks = []
    for tid, item in enumerate(root.findall("item")):
        poses = item.find("poses").findall("item")
        num = lambda p, tag: float(p.find(tag).text)  # noqa: E731
        tracks.append(Track(
            track_id=tid,
            cls=item.find("objectType").text,
            h=float(item.find("h").text), w=float(item.find("w").text), l=float(item.find("l").text),
            first_frame=int(item.find("first_frame").text),
            poses=np.array([[num(p, t) for t in ("tx", "ty", "tz", "rx", "ry", "rz")] for p in poses]),
            occlusion=np.array([int(p.find("occlusion").text) for p in poses]),
            truncation=np.array([int(p.find("truncation").text) for p in poses]),
        ))
    return tracks


def _read_kv(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            try:
                out[k.strip()] = np.array(v.split(), dtype=np.float64)
            except ValueError:
                pass  # e.g. calib_time
    return out


@dataclass(frozen=True)
class RawCalib:
    velo_to_rect: np.ndarray  # (4, 4): Velodyne -> rectified camera 0
    P2: np.ndarray  # (3, 4): rectified camera 0 -> image_02 pixels

    def project(self, velo_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (N, 2) and depth (N,) of Velodyne points in image_02."""
        hom = np.c_[velo_xyz, np.ones(len(velo_xyz))]
        cam = hom @ self.velo_to_rect.T
        uvw = cam @ self.P2.T
        depth = uvw[:, 2]
        return uvw[:, :2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)[:, None], depth


def read_raw_calib(date_dir: str | Path) -> RawCalib:
    date_dir = Path(date_dir)
    v2c = _read_kv(date_dir / "calib_velo_to_cam.txt")
    c2c = _read_kv(date_dir / "calib_cam_to_cam.txt")
    tr = np.eye(4)
    tr[:3, :3] = v2c["R"].reshape(3, 3)
    tr[:3, 3] = v2c["T"]
    rect = np.eye(4)
    rect[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
    return RawCalib(velo_to_rect=rect @ tr, P2=c2c["P_rect_02"].reshape(3, 4))


def box_corners(centre_bottom: np.ndarray, yaw: float, l: float, w: float, h: float) -> np.ndarray:
    """8 corners (Velodyne frame) of a tracklet box; bottom face first, counter-clockwise."""
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    z = np.array([0, 0, 0, 0, h, h, h, h], dtype=float)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * x - s * y, s * x + c * y, z], axis=1) + centre_bottom


def crop_box(velo_xyz: np.ndarray, centre_bottom: np.ndarray, yaw: float, l: float, w: float, h: float):
    """Mask of points inside the box, and their coordinates in the z-up box frame (centred)."""
    d = velo_xyz - centre_bottom
    c, s = np.cos(yaw), np.sin(yaw)
    x = c * d[:, 0] + s * d[:, 1]
    y = -s * d[:, 0] + c * d[:, 1]
    z = d[:, 2]
    mask = (np.abs(x) <= l / 2) & (np.abs(y) <= w / 2) & (z >= 0) & (z <= h)
    return mask, np.stack([x[mask], y[mask], z[mask] - h / 2], axis=1)


class RawDrive:
    def __init__(self, root: str | Path, date: str, drive: int):
        self.date_dir = Path(root) / date
        self.dir = self.date_dir / f"{date}_drive_{drive:04d}_sync"
        self.calib = read_raw_calib(self.date_dir)
        self.tracks = read_tracklets(self.dir / "tracklet_labels.xml")
        self.frames = sorted(int(p.stem) for p in (self.dir / "velodyne_points" / "data").glob("*.bin"))

    def image_path(self, frame: int) -> Path:
        return self.dir / "image_02" / "data" / f"{frame:010d}.png"

    def scan(self, frame: int) -> np.ndarray:
        return np.fromfile(self.dir / "velodyne_points" / "data" / f"{frame:010d}.bin", dtype=np.float32).reshape(-1, 4)

    def objects(self, frame: int, scan: np.ndarray | None = None) -> list[FrameObject]:
        scan = self.scan(frame) if scan is None else scan
        xyz = scan[:, :3].astype(np.float64)
        elev = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
        out = []
        for t in self.tracks:
            pose = t.pose_at(frame)
            if pose is None:
                continue
            i = frame - t.first_frame
            centre_bottom, yaw = pose[:3], float(pose[5])
            mask, local = crop_box(xyz, centre_bottom, yaw, t.l, t.w, t.h)
            out.append(FrameObject(
                track_id=t.track_id, cls=t.cls, centre=centre_bottom + [0, 0, t.h / 2], yaw=yaw,
                size=(t.l, t.w, t.h), occlusion=int(t.occlusion[i]), truncation=int(t.truncation[i]),
                points=local.astype(np.float32), elevation=elev[mask].astype(np.float32)))
        return out
