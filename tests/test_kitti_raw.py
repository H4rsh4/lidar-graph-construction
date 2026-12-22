"""KITTI raw-drive tracks, box cropping, and the viewer's edge encoding."""

import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts")))

from src.data.kitti_raw import box_corners, crop_box, read_tracklets  # noqa: E402

POSE = """<item class_id="3" tracking_level="0" version="2">
<tx>{tx}</tx><ty>{ty}</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>{rz}</rz><state>1</state>
<occlusion>{occ}</occlusion><occlusion_kf>0</occlusion_kf><truncation>0</truncation>
<amt_occlusion>-1</amt_occlusion><amt_occlusion_kf>-1</amt_occlusion_kf>
<amt_border_l>-1</amt_border_l><amt_border_r>-1</amt_border_r><amt_border_kf>-1</amt_border_kf></item>"""

XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<!DOCTYPE boost_serialization>
<boost_serialization signature="serialization::archive" version="9">
<tracklets class_id="0" tracking_level="0" version="0">
<count>1</count><item_version>1</item_version>
<item class_id="1" tracking_level="0" version="1">
<objectType>Cyclist</objectType><h>1.7</h><w>0.6</w><l>1.8</l><first_frame>5</first_frame>
<poses class_id="2" tracking_level="0" version="0"><count>2</count><item_version>2</item_version>
{poses}
</poses><finished>1</finished></item>
</tracklets></boost_serialization>"""


def test_read_tracklets(tmp_path):
    path = tmp_path / "tracklet_labels.xml"
    poses = POSE.format(tx=10, ty=2, rz=0.3, occ=0) + POSE.format(tx=9.5, ty=2, rz=0.31, occ=1)
    path.write_text(XML.format(poses=poses))
    (t,) = read_tracklets(path)
    assert (t.cls, t.h, t.w, t.l, t.first_frame) == ("Cyclist", 1.7, 0.6, 1.8, 5)
    assert t.poses.shape == (2, 6) and t.occlusion.tolist() == [0, 1]
    assert t.pose_at(4) is None and t.pose_at(6)[0] == 9.5 and t.pose_at(7) is None


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.4])
def test_crop_box_matches_corners(yaw):
    l, w, h = 4.0, 1.8, 1.5
    centre = np.array([12.0, -3.0, -1.7])
    rng = np.random.default_rng(0)
    local = rng.uniform(-0.49, 0.49, (300, 3)) * [l, w, h] + [0, 0, h / 2]  # inside, bottom at z=0
    c, s = np.cos(yaw), np.sin(yaw)
    velo = np.stack([c * local[:, 0] - s * local[:, 1], s * local[:, 0] + c * local[:, 1], local[:, 2]], 1) + centre
    outside = centre + np.array([[0, 0, h + 0.2], [0, 0, -0.2]])  # above the roof, below the floor
    mask, box = crop_box(np.vstack([velo, outside]), centre, yaw, l, w, h)
    assert mask[:300].all() and not mask[300:].any()
    assert np.allclose(box, local - [0, 0, h / 2])  # centred box frame
    corners = box_corners(centre, yaw, l, w, h)
    assert np.allclose(corners[:4, 2], centre[2]) and np.allclose(corners[4:, 2], centre[2] + h)
    m, _ = crop_box(corners * 0.999 + centre * 0.001, centre, yaw, l, w, h)
    assert m.all()


def decode_edges(buf: bytes, offset: int = 0):
    """Python mirror of the viewer's decoder in viewer/app.js."""
    (ne,) = struct.unpack_from("<I", buf, offset)
    d0 = np.frombuffer(buf, "<u2", ne, offset + 4)
    d1 = np.frombuffer(buf, "<u2", ne, offset + 4 + 2 * ne)
    a = np.cumsum(d0.astype(np.int64))
    return np.stack([a, a + d1])


def test_viewer_edge_encoding_roundtrip():
    from export_drive_viewer import encode_edges

    rng = np.random.default_rng(1)
    pairs = np.unique(np.sort(rng.integers(0, 512, (2, 3000)), axis=0), axis=1)
    pairs = pairs[:, pairs[0] < pairs[1]]
    decoded = decode_edges(encode_edges(pairs))
    assert np.array_equal(decoded, pairs[:, np.lexsort((pairs[1], pairs[0]))])
    assert decode_edges(encode_edges(np.zeros((2, 0), np.int64))).shape == (2, 0)
