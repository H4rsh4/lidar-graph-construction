"""Read KITTI object-benchmark files and cut labelled objects out of Velodyne scans.

Conventions follow the KITTI devkit:

* ``label_2`` boxes live in the rectified camera frame (x right, y down, z forward).
  ``location`` is the centre of the box's *bottom* face and ``rotation_y`` turns the
  box about the camera y axis.
* ``calib`` gives ``Tr_velo_to_cam`` (3x4) and ``R0_rect`` (3x3); a Velodyne point p
  maps to the rectified camera frame as ``R0_rect @ (Tr_velo_to_cam @ [p, 1])``.

Objects are returned in a z-up box frame: origin at the box centre, +X along the box
length (heading), +Y along its width, +Z up. That frame is a proper rotation of the
camera frame, so distances (and therefore every graph built on the points) are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ("Car", "Pedestrian", "Cyclist")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# KITTI difficulty rules (devkit cpp/evaluate_object.cpp):
# (min 2D box height in px, max occlusion level, max truncation)
_DIFFICULTY_RULES = ((40.0, 0, 0.15), (25.0, 1, 0.30), (25.0, 2, 0.50))
DIFFICULTY_NAMES = ("easy", "moderate", "hard")
OCCLUSION_NAMES = ("fully visible", "partly occluded", "largely occluded", "unknown")


@dataclass(frozen=True)
class Calib:
    R0_rect: np.ndarray  # (3, 3)
    Tr_velo_to_cam: np.ndarray  # (3, 4)

    def velo_to_rect(self, pts: np.ndarray) -> np.ndarray:
        """Map (N, 3) Velodyne points to the rectified camera frame."""
        pts = np.asarray(pts, dtype=np.float64)
        cam = pts @ self.Tr_velo_to_cam[:, :3].T + self.Tr_velo_to_cam[:, 3]
        return cam @ self.R0_rect.T


@dataclass(frozen=True)
class Label:
    cls: str
    truncated: float
    occluded: int
    alpha: float
    bbox: tuple[float, float, float, float]  # left, top, right, bottom (px)
    h: float
    w: float
    l: float
    location: tuple[float, float, float]  # bottom-face centre, rectified camera frame
    rotation_y: float

    @property
    def bbox_height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def range_m(self) -> float:
        """Horizontal distance from the camera to the box centre, in metres."""
        x, _, z = self.location
        return float(np.hypot(x, z))


def read_calib(path: str | Path) -> Calib:
    values: dict[str, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        values[key.strip()] = np.array(raw.split(), dtype=np.float64)
    return Calib(
        R0_rect=values["R0_rect"].reshape(3, 3),
        Tr_velo_to_cam=values["Tr_velo_to_cam"].reshape(3, 4),
    )


def read_labels(path: str | Path) -> list[Label]:
    labels = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 15:
            continue
        labels.append(
            Label(
                cls=f[0],
                truncated=float(f[1]),
                occluded=int(float(f[2])),
                alpha=float(f[3]),
                bbox=(float(f[4]), float(f[5]), float(f[6]), float(f[7])),
                h=float(f[8]),
                w=float(f[9]),
                l=float(f[10]),
                location=(float(f[11]), float(f[12]), float(f[13])),
                rotation_y=float(f[14]),
            )
        )
    return labels


def read_velodyne(path: str | Path) -> np.ndarray:
    """Return the scan as (N, 4) float32: x, y, z, reflectance."""
    return np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)


def kitti_difficulty(bbox_height: float, occluded: int, truncated: float) -> int:
    """0 = easy, 1 = moderate, 2 = hard, -1 = below KITTI's 'hard' bar."""
    for level, (min_h, max_occ, max_trunc) in enumerate(_DIFFICULTY_RULES):
        if bbox_height >= min_h and occluded <= max_occ and truncated <= max_trunc:
            return level
    return -1


def box_frame_coords(rect_pts: np.ndarray, label: Label) -> np.ndarray:
    """Express rectified-camera points in the label's z-up box frame (see module doc)."""
    d = rect_pts - np.asarray(label.location, dtype=np.float64)
    c, s = np.cos(label.rotation_y), np.sin(label.rotation_y)
    # Object axes in the camera frame, from the devkit's box corners: the camera point is
    # R_y(ry) @ obj + location with R_y = [[c, 0, s], [0, 1, 0], [-s, 0, c]], so obj = R_y^T d.
    ox = c * d[:, 0] - s * d[:, 2]
    oy = d[:, 1]
    oz = s * d[:, 0] + c * d[:, 2]
    # z-up frame: X = ox (length), Y = oz (width), Z = -oy (up), origin at mid-height.
    return np.stack([ox, oz, -oy - label.h / 2.0], axis=1)


def points_in_box(rect_pts: np.ndarray, label: Label) -> tuple[np.ndarray, np.ndarray]:
    """Return (mask over rect_pts, box-frame coordinates of the points inside)."""
    local = box_frame_coords(rect_pts, label)
    mask = (
        (np.abs(local[:, 0]) <= label.l / 2.0)
        & (np.abs(local[:, 1]) <= label.w / 2.0)
        & (np.abs(local[:, 2]) <= label.h / 2.0)
    )
    return mask, local[mask]


def elevation_deg(velo_xyz: np.ndarray) -> np.ndarray:
    """Elevation angle of each Velodyne point as seen from the sensor, in degrees.

    An HDL-64E fires 64 lasers at fixed elevations about 0.33-0.5 deg apart, so this
    angle identifies the scan line ("ring") a point came from.
    """
    x, y, z = velo_xyz[:, 0], velo_xyz[:, 1], velo_xyz[:, 2]
    return np.degrees(np.arctan2(z, np.hypot(x, y)))
