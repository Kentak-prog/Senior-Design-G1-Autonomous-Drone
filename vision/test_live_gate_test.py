"""Offline tests for live_gate_test.py (no drone, no feed, no CNN). Run: python3 test_live_gate_test.py"""

import os
import sys
import tempfile

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from live_gate_test import Lens, load_calib, quad_from_contour  # noqa: E402
from gate_pose import estimate_gate_pose  # noqa: E402

APPROX = os.path.join(_HERE, "calib", "hires_front_small_approx.yml")


def test_load_approx_calib():
    K, D, fisheye, size = load_calib(APPROX)
    assert size == (1024, 768), size
    assert not fisheye
    assert np.allclose(K, [[504.9, 0, 512], [0, 504.9, 384], [0, 0, 1]])
    assert np.allclose(D, 0)


def test_lens_rescales_to_frame_size():
    K, D, fe, size = load_calib(APPROX)
    lens = Lens(K, D, fe, size, (512, 384), calibrated=True)
    assert np.isclose(lens.K[0, 0], 504.9 / 2) and np.isclose(lens.K[0, 2], 256)
    assert np.isclose(K[0, 0], 504.9), "Lens must not modify the caller's K"


def test_fisheye_detected_from_4_coeffs():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "fe.yml")
        fs = cv2.FileStorage(p, cv2.FILE_STORAGE_WRITE)
        fs.write("M", np.array([[400., 0, 320], [0, 400, 240], [0, 0, 1]]))
        fs.write("D", np.array([[0.1], [0.01], [0.0], [0.0]]))
        fs.release()
        _, D, fisheye, _ = load_calib(p)
        assert fisheye and D.size == 4
        lens = Lens(*load_calib(p)[:3], (0, 0), (640, 480), calibrated=True)
        px = np.array([[100., 80.], [500., 400.]])
        assert np.allclose(lens.to_image(lens.to_pinhole(px)), px, atol=0.05)


def test_quad_from_square_contour():
    m = np.zeros((200, 200), np.uint8)
    cv2.rectangle(m, (50, 60), (150, 160), 255, -1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    q = quad_from_contour(cnts[0])
    assert q.shape == (4, 2)
    assert np.allclose(sorted(q[:, 0]), [50, 50, 150, 150], atol=1)


def test_real_gate_label_range():
    """Hand-labelled frame 720 of real_gate_01 (0.914 m gate, approx intrinsics) solves to ~1.75 m."""
    K, D, fe, size = load_calib(APPROX)
    lens = Lens(K, D, fe, size, size, calibrated=True)
    c = np.array([[458.96, 85.25], [723.17, 87.52], [750.03, 347.32], [452.68, 347.01]])
    g = estimate_gate_pose(lens.to_pinhole(c), lens.intr, gate_side=0.9144, assume_ordered=True)
    assert abs(g.range_m - 1.75) < 0.03, g.range_m
    assert g.reprojection_error_px < 2.0


def test_hybrid_finds_rolled_opening():
    """A 45 deg rolled coral frame with a bump on the opening: the hybrid detector returns the
    opening's 4 corners (not the box), and a box with no frame in it falls back to "bbox"."""
    from live_gate_test import HybridDetector
    img = np.full((768, 1024, 3), 40, np.uint8)
    c, r_out, r_in = np.array([512.0, 384.0]), 200.0, 175.0
    diamond = lambda r: np.array([c + r * np.array([np.cos(a), np.sin(a)])  # noqa: E731
                                  for a in np.radians([0, 90, 180, 270])])
    cv2.fillPoly(img, [diamond(r_out).astype(np.int32)], (80, 110, 230))       # coral (BGR)
    cv2.fillPoly(img, [diamond(r_in).astype(np.int32)], (40, 40, 40))
    cv2.circle(img, (512 + 80, 384 - 80), 12, (80, 110, 230), -1)              # "hand" bump on the inner edge
    gate_box = np.array([[312, 184], [712, 184], [712, 584], [312, 584]], float)
    empty_box = np.array([[20, 20], [120, 20], [120, 120], [20, 120]], float)
    fake_cnn = lambda bgr: [(gate_box, 0.9, "bbox"), (empty_box, 0.5, "bbox")]  # noqa: E731
    out = HybridDetector(fake_cnn, (0, 80, 50), (12, 255, 255))(img)
    (q, _, src), (_, _, src2) = out
    assert src == "yolo+color", src
    want = diamond(r_in)
    err = max(np.linalg.norm(want - p, axis=1).min() for p in q)
    assert err < 6.0, (q, err)
    assert src2 == "bbox", src2


def _square_gate(bar_colors, bg=(200, 200, 200)):
    """A square coral ring (outer 400 px, inner 350 px) on a plain background; bar_colors gives the
    BGR color of the top, right, bottom and left bar. Returns the image, the CNN box, the opening."""
    img = np.full((768, 1024, 3), bg, np.uint8)
    o, i = (312, 184, 712, 584), (337, 209, 687, 559)
    top, right, bottom, left = bar_colors
    cv2.rectangle(img, (o[0], o[1]), (o[2], i[1]), top, -1)
    cv2.rectangle(img, (i[2], o[1]), (o[2], o[3]), right, -1)
    cv2.rectangle(img, (o[0], i[3]), (o[2], o[3]), bottom, -1)
    cv2.rectangle(img, (o[0], o[1]), (i[0], o[3]), left, -1)
    cv2.rectangle(img, (i[0], i[1]), (i[2], i[3]), bg, -1)
    box = np.array([[o[0], o[1]], [o[2], o[1]], [o[2], o[3]], [o[0], o[3]]], float)
    opening = np.array([[i[0], i[1]], [i[2], i[1]], [i[2], i[3]], [i[0], i[3]]], float)
    return img, box, opening


def _corner_err(q, want):
    return max(np.linalg.norm(want - p, axis=1).min() for p in q)


def test_hybrid_brightness_pass_backlit_and_glare():
    """Room brightness. (1) Backlit: in front of a bright window the camera darkens the top bar
    to a dull, hue-wrapped red (BGR (60, 54, 73), measured on the real gate: H 170, S 66, V 73),
    outside the fixed band, so the ring has a gap. (2) Glare: a light's bloom washes the
    top-right corner out to white. In both, the fixed band alone falls back to "bbox"; the
    brightness pass bridges the gap and returns the opening's corners."""
    from live_gate_test import HybridDetector
    coral, dull = (80, 110, 230), (60, 54, 73)
    img, box, want = _square_gate((dull, coral, coral, coral))
    cnn = lambda bgr: [(box, 0.9, "bbox")]  # noqa: E731
    assert HybridDetector(cnn, (0, 80, 50), (12, 255, 255), adaptive=False)(img)[0][2] == "bbox"
    q, _, src = HybridDetector(cnn, (0, 80, 50), (12, 255, 255))(img)[0]
    assert src == "yolo+color", src
    assert _corner_err(q, want) < 3.0, (q, _corner_err(q, want))

    img, box, want = _square_gate((coral,) * 4, bg=(120, 120, 120))
    yy, xx = np.mgrid[:768, :1024]
    g = np.exp(-((xx - 700) ** 2 + (yy - 196) ** 2) / (2 * 30.0 ** 2))[..., None]
    img = np.clip(img * (1 - g) + 255 * g, 0, 255).astype(np.uint8)
    assert HybridDetector(cnn, (0, 80, 50), (12, 255, 255), adaptive=False)(img)[0][2] == "bbox"
    q, _, src = HybridDetector(cnn, (0, 80, 50), (12, 255, 255))(img)[0]
    assert src == "yolo+color", src
    assert _corner_err(q, want) < 4.0, (q, _corner_err(q, want))


def test_hybrid_brightness_pass_ignores_bumps():
    """The brightness pass adds only pieces that bridge a gap. A dull reddish patch inside the
    opening touching ONE corner (it cut that corner off by 24 px on a real 40 deg frame before
    this rule) must not move the corners, while the backlit top bar is still bridged."""
    from live_gate_test import HybridDetector
    coral, dull = (80, 110, 230), (60, 54, 73)
    img, box, want = _square_gate((dull, coral, coral, coral))
    cv2.circle(img, (337, 559), 120, dull, -1)                                  # bottom-left corner
    cv2.rectangle(img, (312, 559), (712, 584), coral, -1)                       # bars back on top
    cv2.rectangle(img, (312, 184), (337, 584), coral, -1)
    cnn = lambda bgr: [(box, 0.9, "bbox")]  # noqa: E731
    q, _, src = HybridDetector(cnn, (0, 80, 50), (12, 255, 255))(img)[0]
    assert src == "yolo+color", src
    assert _corner_err(q, want) < 3.0, (q, _corner_err(q, want))


class _FakeExportedYolo:
    """Stands in for an exported .onnx/.tflite box model: input 480x640, output (1, 5, N) with
    boxes (cx, cy, w, h) in input pixels and one class score. noise > 0 = a backend whose output
    changes run to run (what the Mac's GPU did)."""

    def __init__(self, anchors, noise=0.0):
        self.size, self.anchors, self.noise = (480, 640), np.array(anchors, np.float32).T, noise
        self.rng = np.random.default_rng(0)

    def __call__(self, blob):
        assert blob.shape == (1, 3, 480, 640), blob.shape
        out = np.zeros((1, 5, 100), np.float32)
        out[0, :, : self.anchors.shape[1]] = self.anchors
        return out + self.noise * self.rng.random(out.shape, dtype=np.float32)


def _exported_detector(fake):
    """A CnnDetector on the exported-model path, without loading a model file."""
    from live_gate_test import CnnDetector
    sys.path.insert(0, os.path.join(_HERE, "yolo_gate"))
    from bench_yolo import letterbox, decode
    d = CnnDetector.__new__(CnnDetector)
    d.model, d.backend, d.conf, d.iou = None, fake, 0.4, 0.5
    d._letterbox, d._decode = letterbox, decode
    return d


def test_exported_model_boxes_in_frame_pixels():
    """1024x768 frame -> 640x480 input (scale 0.625, no padding): boxes come back in frame pixels,
    clipped to the frame like Ultralytics', below --conf dropped."""
    fake = _FakeExportedYolo([[320, 240, 200, 100, 0.9],     # -> x 352..672, y 304..464
                              [630, 100, 40, 40, 0.8],       # runs off the right edge -> x2 clipped to 1024
                              [100, 100, 20, 20, 0.2]])      # under conf 0.4
    out = _exported_detector(fake)(np.zeros((768, 1024, 3), np.uint8))
    assert len(out) == 2, out
    boxes = {round(s, 1): q for q, s, src in out}
    assert all(src == "bbox" for _, _, src in out)
    assert np.allclose(boxes[0.9], [[352, 304], [672, 304], [672, 464], [352, 464]], atol=1e-3), boxes[0.9]
    assert np.isclose(boxes[0.8][:, 0].max(), 1024), boxes[0.8]


def test_exported_model_refuses_unrepeatable_backend():
    fake = _FakeExportedYolo([[320, 240, 200, 100, 0.9]], noise=5.0)
    try:
        _exported_detector(fake)(np.zeros((768, 1024, 3), np.uint8))
    except SystemExit as e:
        assert "run to run" in str(e), e
    else:
        raise AssertionError("an unrepeatable backend must stop the run")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"  ok  {name}")
    print("All tests passed.")
