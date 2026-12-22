"""KITTI parsing and box cropping, checked on synthetic frames with known answers."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.kitti import (  # noqa: E402
    Calib,
    Label,
    box_frame_coords,
    kitti_difficulty,
    points_in_box,
    read_calib,
    read_labels,
)

# Velodyne (x fwd, y left, z up) -> camera (x right, y down, z fwd), no offset.
VELO_TO_CAM = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=np.float64)
IDENTITY_CALIB = Calib(R0_rect=np.eye(3), Tr_velo_to_cam=VELO_TO_CAM)


def make_label(ry=0.0, loc=(2.0, 1.5, 10.0), h=1.5, w=1.6, l=4.0, cls="Car"):
    return Label(cls=cls, truncated=0.0, occluded=0, alpha=0.0, bbox=(0, 0, 10, 50),
                 h=h, w=w, l=l, location=loc, rotation_y=ry)


def test_read_calib_and_labels(tmp_path):
    calib = tmp_path / "calib.txt"
    calib.write_text(
        "P2: " + " ".join(["1"] * 12) + "\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 0 -1 0 0 0 0 -1 0 1 0 0 0\n"
    )
    c = read_calib(calib)
    assert np.allclose(c.Tr_velo_to_cam, VELO_TO_CAM)
    label = tmp_path / "label.txt"
    label.write_text(
        "Car 0.00 1 -1.5 100 150 200 250 1.50 1.60 4.00 2.00 1.50 10.00 0.30\n"
        "DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n"
    )
    labs = read_labels(label)
    assert [x.cls for x in labs] == ["Car", "DontCare"]
    assert labs[0].occluded == 1 and labs[0].bbox_height == 100
    assert (labs[0].h, labs[0].w, labs[0].l) == (1.5, 1.6, 4.0)
    assert labs[0].range_m == pytest.approx(np.hypot(2.0, 10.0))


def test_velo_to_rect():
    pts = np.array([[10.0, 2.0, -1.0]])  # 10 m ahead, 2 m left, 1 m below the sensor
    assert np.allclose(IDENTITY_CALIB.velo_to_rect(pts), [[-2.0, 1.0, 10.0]])


@pytest.mark.parametrize("ry", [0.0, 0.7, -2.1, np.pi / 2])
def test_box_frame_roundtrip(ry):
    """Points built in the box frame land back at the same box-frame coordinates."""
    lab = make_label(ry=ry)
    rng = np.random.default_rng(0)
    local = rng.uniform(-1, 1, (200, 3)) * [lab.l / 2, lab.w / 2, lab.h / 2]
    # box frame (X len, Y width, Z up, centre) -> devkit object frame (x len, y down, z width)
    obj = np.stack([local[:, 0], -(local[:, 2] + lab.h / 2), local[:, 1]], axis=1)
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # devkit R_y
    cam = obj @ R.T + np.asarray(lab.location)
    assert np.allclose(box_frame_coords(cam, lab), local, atol=1e-9)
    mask, inside = points_in_box(cam, lab)
    assert mask.all() and np.allclose(inside, local, atol=1e-9)


def test_points_in_box_rejects_outside_and_respects_heading():
    # Car heading along camera z (ry = -pi/2): its 4 m length runs forward/backward.
    lab = make_label(ry=-np.pi / 2, loc=(0.0, 1.0, 10.0), h=1.5, w=1.6, l=4.0)
    centre_y = 1.0 - 0.75  # camera y of the box mid-height
    inside = np.array([[0.0, centre_y, 11.9], [0.7, centre_y, 10.0], [0.0, 0.95, 10.0]])
    outside = np.array([[0.0, centre_y, 12.1],   # past the front
                        [0.9, centre_y, 10.0],   # beyond half-width
                        [0.0, 1.05, 10.0],       # below the bottom face
                        [1.9, centre_y, 10.0]])  # would be inside if length ran along x
    mask, _ = points_in_box(np.concatenate([inside, outside]), lab)
    assert mask.tolist() == [True] * 3 + [False] * 4


def test_box_frame_is_a_rotation():
    lab = make_label(ry=1.1)
    pts = np.random.default_rng(1).normal(size=(50, 3)) * 5 + np.asarray(lab.location)
    local = box_frame_coords(pts, lab)
    d0 = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    d1 = np.linalg.norm(local[:, None] - local[None], axis=-1)
    assert np.allclose(d0, d1)


def test_kitti_difficulty():
    assert kitti_difficulty(45, 0, 0.0) == 0
    assert kitti_difficulty(45, 1, 0.0) == 1
    assert kitti_difficulty(30, 0, 0.0) == 1
    assert kitti_difficulty(30, 2, 0.4) == 2
    assert kitti_difficulty(20, 0, 0.0) == -1
    assert kitti_difficulty(45, 3, 0.0) == -1
