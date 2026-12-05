"""
Live real-camera gate test: VOXL Portal MJPEG feed -> gate detector -> PnP ->
overlay video + per-frame CSV.

    adb forward tcp:8080 tcp:80          # VOXL Portal on localhost:8080
    # pink 36 in lab gate (0.864 m opening), YOLO box + color corners, calibrated hires_front:
    ~/venvs/yolo/bin/python live_gate_test.py --detector hybrid \
        --model yolo_gate/weights/pink_det_v1_yolo11n.pt --device mps \
        --gate-side 0.8636 --calib calib/hires_front_1024x768.yml --duration 300 \
        --out-dir live_runs/hybrid_live_02 --show
    # color only (no CNN), same gate:
    python3 live_gate_test.py --detector color --hsv-lo 0 80 50 --hsv-hi 12 255 255 \
        --close-px 31 --gate-side 0.8636 --calib calib/hires_front_1024x768.yml \
        --duration 300 --out-dir live_runs/pink_gate_04 --show

    # ON THE DRONE, in the docker/voxl2-tflite-gpu container (no Ultralytics): an exported model,
    # .tflite on the GPU (--delegate gpu) or CPU, or .onnx; the feed is VOXL Portal on localhost:
    python3 vision/live_gate_test.py --detector hybrid \
        --model vision/yolo_gate/weights/pink_det_v1_480x640_float16.tflite --delegate gpu \
        --url http://localhost/video_raw/hires_front_small_color --gate-side 0.8636 \
        --calib vision/calib/hires_front_1024x768.yml --duration 120 --out-dir vision/live_runs/onboard_hybrid_01
    # add --serve-port 8091 to watch the overlay live: http://<drone-ip>:8091/ (e.g. http://192.168.8.1:8091/
    # on the drone's softAP Wi-Fi); /stream is the MJPEG, /snapshot.jpg one frame, /latest.json the
    # newest frame's gate poses (camera frame), read by px4/fly_min_snap_offboard.py --camera-url
    # add --mavlink udpin:127.0.0.1:14602 (with vision/mavlink_tee.py running, PYTHONPATH=/repo/.pylibs) to
    # record PX4's pose with every run (px4_pose.csv): gate_error_eval/real_gate_errors.py px4 <run>
    # places the gates in PX4's frame from it

(Ultralytics lives in its own venv, ~/venvs/yolo: pip install ultralytics pandas. Only a .pt needs it;
an .onnx / .tflite runs through yolo_gate/bench_yolo.py's backends, and stops at the first frame if
the backend gives different output for the same frame twice, as the Mac's GPU did.
Tye's NumPy CNN: --detector tye; --no-color-checks for a non-purple gate.)

Feed: http://localhost:8080/video_raw/<pipe> is multipart MJPEG (boundary
"--foo"). It is parsed here by JPEG SOI/EOI markers, not by OpenCV's
VideoCapture, which is unreliable on multipart streams. Only the newest frame
is processed; older ones are dropped ("never queue").

Detector (--detector):
  cnn    Ultralytics YOLO weights (--model). Uses, in order of preference:
         4 keypoints (pose model, corners in model keypoint order, re-ordered
         by gate_pose.order_corners), else a segmentation mask (largest
         contour -> 4-gon), else the bounding box (axis-aligned: gives range
         and bearing but NO gate orientation; flagged "bbox" in the CSV).
  color  vision/color_gate_detector.py with --hsv-lo/--hsv-hi (default magenta).
         --close-px bridges gaps in the pink loop (the real gate's taped joints).
  hybrid CNN box (--model, a bbox model) then the gate OPENING's corners found
         by color inside that box (rolled / partly occluded gates); falls back
         to the box ("bbox") when no opening is found. A bbox-only fix uses
         --bbox-side (outer square) and is dropped ("bbox-rej") above
         --bbox-max-reproj px: it assumes a facing, unrolled gate.

Intrinsics: --calib takes an OpenCV FileStorage yaml with M (or K /
camera_matrix) and D (or distortion_coefficients), optional "distortion_model:
fisheye" (VOXL's voxl-calibrate-camera writes this format). Fisheye corners
are undistorted to the pinhole K before PnP. Without --calib, --hfov-deg
builds an ideal pinhole: on this lens (heavy barrel distortion) that is only a
plumbing check, and every overlay frame says UNCALIBRATED.

Pose is in the OpenCV camera frame (+X right, +Y down, +Z forward). No world
frame: this test has no ground truth, so compare range against a tape measure.
"""

import argparse
import csv
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from camera import CameraIntrinsics  # noqa: E402
from gate_pose import estimate_gate_pose, project_gate, order_corners  # noqa: E402


# --------------------------------------------------------------------------- feed

class Px4PoseLogger:
    """PX4's pose over MAVLink (--mavlink), written to px4_pose.csv in the run folder on the same clock
    (time.time()) as detections.csv's t_wall, so every camera frame can be put in PX4's local frame
    (NED, the frame PX4 flies in) afterwards: gate_error_eval/real_gate_errors.py px4 <run>.

    One row per LOCAL_POSITION_NED, with the newest ATTITUDE_QUATERNION (body FRD -> NED, w x y z) and
    its age. On the VOXL 2 run mavlink_tee.py and connect to one of its ports, e.g.
    udpin:127.0.0.1:14602, so a flight script can use PX4's link at the same time."""

    FIELDS = ["t_wall", "time_boot_ms", "x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz", "att_age_s"]

    def __init__(self, connection, path, rate_hz=30.0):
        from pymavlink import mavutil      # only needed with --mavlink (PYTHONPATH=/repo/.pylibs in the container)
        self.m = mavutil.mavlink_connection(connection, source_system=246, source_component=191)
        self.mavutil = mavutil
        self.rate_hz = rate_hz
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(self.FIELDS)
        self.n, self.q, self.t_q = 0, None, None
        self.latest = None                 # (t_wall, x, y, z) for the overlay / status line
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _request_rates(self):
        mav = self.mavutil.mavlink
        for msg_id in (mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mav.MAVLINK_MSG_ID_ATTITUDE_QUATERNION):
            self.m.mav.command_long_send(1, 1, mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msg_id,
                                         1e6 / self.rate_hz, 0, 0, 0, 0, 0)

    def _run(self):
        requested = False
        try:
            while not self._stop.is_set():
                msg = self.m.recv_match(type=["LOCAL_POSITION_NED", "ATTITUDE_QUATERNION", "HEARTBEAT"],
                                        blocking=True, timeout=0.5)
                if msg is None or msg.get_srcSystem() != 1:
                    continue
                t = time.time()
                kind = msg.get_type()
                if kind == "HEARTBEAT" and not requested:
                    self._request_rates()            # once PX4 is heard, so the request has a reply path
                    requested = True
                elif kind == "ATTITUDE_QUATERNION":
                    self.q, self.t_q = (msg.q1, msg.q2, msg.q3, msg.q4), t
                elif kind == "LOCAL_POSITION_NED":
                    q = self.q or (float("nan"),) * 4
                    age = (t - self.t_q) if self.t_q else float("nan")
                    self.w.writerow([f"{t:.4f}", msg.time_boot_ms, *(f"{v:.4f}" for v in
                                     (msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz)),
                                     *(f"{v:.6f}" for v in q), f"{age:.3f}"])
                    self.n += 1
                    self.latest = (t, msg.x, msg.y, msg.z)
                    if self.n % 30 == 0:
                        self.f.flush()
        except Exception as e:                     # noqa: BLE001 -- report, never kill the camera test
            self.error = repr(e)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.f.close()


class OverlayServer:
    """Serves the newest annotated frame over HTTP (--serve-port), for watching the detector live
    from a browser on the drone's network: http://<drone-ip>:<port>/ (page), /stream (MJPEG),
    /snapshot.jpg, /latest.json (the newest frame's detections, camera frame). The drone container runs with --network host, so the port is the drone's.
    Each viewer gets only the newest frame (a slow viewer skips frames, never slows the test)."""

    PAGE = (b"<!doctype html><html><head><title>gate test overlay</title>"
            b"<style>body{margin:0;background:#111;color:#ccc;font:14px sans-serif}"
            b"img{display:block;max-width:100vw;max-height:100vh;margin:auto}</style></head>"
            b"<body><img src='/stream' alt='overlay'></body></html>")

    def __init__(self, port, host="0.0.0.0"):
        import http.server
        self._jpg, self._seq = None, 0
        self._cond = threading.Condition()
        srv = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self._send(200, "text/html", srv.PAGE)
                elif self.path.startswith("/latest.json"):
                    self._send(200, "application/json", srv.latest_json())
                elif self.path.startswith("/snapshot"):
                    jpg = srv.wait_frame(0, 5.0)[1]
                    if jpg is None:
                        self._send(503, "text/plain", b"no frame yet")
                    else:
                        self._send(200, "image/jpeg", jpg)
                elif self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    seq = 0
                    try:
                        while True:
                            seq, jpg = srv.wait_frame(seq, 5.0)
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass                       # viewer closed the page
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish_dets(self, t_wall, frame, dets):
        """Newest frame's detections for /latest.json (px4/fly_min_snap_offboard.py --camera-url)."""
        import json
        out = []
        for d in dets:
            g = d["det"]
            row = {"src": d["src"], "score": round(float(d["score"]), 3)}
            if g is not None:
                x, y, z = (float(v) for v in g.T_cam_gate[:3, 3])
                nx, ny, nz = (float(v) for v in g.T_cam_gate[:3, 2])      # gate normal (its +Z axis)
                row.update(range_m=round(float(g.range_m), 3), x_m=round(x, 3), y_m=round(y, 3), z_m=round(z, 3),
                           nx=round(nx, 3), ny=round(ny, 3), nz=round(nz, 3),
                           reproj_px=round(float(g.reprojection_error_px), 2))
            out.append(row)
        with self._cond:
            self._dets = {"t_wall": t_wall, "frame": frame, "detections": out}

    def latest_json(self):
        """age_s is computed here, on the drone's clock: the drone's and a laptop's clocks differ."""
        import json
        with self._cond:
            d = dict(getattr(self, "_dets", None) or {"t_wall": 0.0, "frame": -1, "detections": []})
        d["age_s"] = round(time.time() - d["t_wall"], 3) if d["t_wall"] else None
        return json.dumps(d).encode()

    def publish(self, jpg_bytes):
        with self._cond:
            self._jpg, self._seq = bytes(jpg_bytes), self._seq + 1
            self._cond.notify_all()

    def wait_frame(self, after_seq, timeout):
        """(seq, jpg) of a frame newer than after_seq; (after_seq, None) on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > after_seq, timeout)
            return (self._seq, self._jpg) if self._seq > after_seq else (after_seq, None)

    def stop(self):
        self.httpd.shutdown()


class MjpegReader:
    """Background thread keeping only the newest decoded BGR frame."""

    def __init__(self, url: str, timeout: float = 5.0):
        self.url, self.timeout = url, timeout
        self._lock = threading.Lock()
        self._frame, self._seq, self._t = None, 0, 0.0
        self._stop = threading.Event()
        self.error = None
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        try:
            resp = urllib.request.urlopen(self.url, timeout=self.timeout)
            buf = b""
            while not self._stop.is_set():
                chunk = resp.read(65536)
                if not chunk:
                    raise IOError("feed closed")
                buf += chunk
                # newest complete JPEG in the buffer
                end = buf.rfind(b"\xff\xd9")
                if end < 0:
                    continue
                start = buf.rfind(b"\xff\xd8", 0, end)
                if start < 0:
                    buf = buf[end + 2:]
                    continue
                jpg, buf = buf[start:end + 2], buf[end + 2:]
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                with self._lock:
                    self._frame, self._t = img, time.time()
                    self._seq += 1
        except Exception as e:  # surfaced by the main loop
            self.error = e

    def latest(self, after_seq: int):
        with self._lock:
            if self._seq > after_seq:
                return self._seq, self._t, self._frame
        return after_seq, None, None

    def stop(self):
        self._stop.set()


# -------------------------------------------------------------------- intrinsics

def load_calib(path: str):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise IOError(f"cannot open {path}")

    def mat(*names):
        for n in names:
            node = fs.getNode(n)
            if not node.empty():
                return node.mat()
        return None

    K = mat("M", "K", "camera_matrix")
    D = mat("D", "distortion_coefficients", "dist_coeffs")
    model_node = fs.getNode("distortion_model")
    model = model_node.string() if not model_node.empty() else ""
    w = fs.getNode("width").real() or fs.getNode("image_width").real()
    h = fs.getNode("height").real() or fs.getNode("image_height").real()
    fs.release()
    if K is None:
        raise ValueError(f"{path}: no camera matrix (M/K/camera_matrix)")
    D = np.zeros(5) if D is None else D.ravel()
    fisheye = model.lower().startswith(("fisheye", "equidistant")) or D.size == 4
    return K.astype(float), D.astype(float), fisheye, (int(w), int(h))


class Lens:
    """Maps detected (distorted) pixel corners to the pinhole intrinsics PnP uses."""

    def __init__(self, K, D, fisheye, calib_size, frame_size, calibrated: bool):
        fw, fh = frame_size
        K = K.copy()
        if calib_size[0] and calib_size[0] != fw:   # calibrated at another res
            s = fw / calib_size[0]
            K[:2] *= s
        self.K, self.D, self.fisheye, self.calibrated = K, D, fisheye, calibrated
        self.intr = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                                     width=fw, height=fh,
                                     distortion=np.zeros(5) if fisheye else D)

    def to_pinhole(self, px: np.ndarray) -> np.ndarray:
        if not self.fisheye:
            return px                       # solvePnP handles k1..k3 itself
        pts = px.reshape(-1, 1, 2).astype(np.float64)
        und = cv2.fisheye.undistortPoints(pts, self.K, self.D.reshape(4, 1), P=self.K)
        return und.reshape(-1, 2)

    def to_image(self, px_pinhole: np.ndarray) -> np.ndarray:
        """Pinhole pixels -> distorted image pixels (for drawing reprojections)."""
        if not self.fisheye:
            return px_pinhole
        Kinv = np.linalg.inv(self.K)
        h = np.c_[px_pinhole, np.ones(len(px_pinhole))] @ Kinv.T
        d = cv2.fisheye.distortPoints(h[:, None, :2].astype(np.float64),
                                      self.K, self.D.reshape(4, 1))
        return d.reshape(-1, 2)


# ---------------------------------------------------------------------- detectors

def quad_from_contour(cnt):
    peri = cv2.arcLength(cnt, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float64)
    box = cv2.boxPoints(cv2.minAreaRect(cnt))
    return box.astype(np.float64)


class CnnDetector:
    """YOLO gate detector. A .pt runs through Ultralytics; an exported box model (.onnx, or .tflite
    on the CPU or the VOXL 2's GPU) runs through yolo_gate/bench_yolo.py's backends instead, with
    only numpy + OpenCV + onnxruntime / libgate_tflite: what the drone's container has."""

    def __init__(self, weights: str, conf: float, imgsz: int, device=None, delegate="cpu", threads=0,
                 iou=0.5):
        self.conf, self.iou = conf, iou
        if weights.endswith((".onnx", ".tflite")):
            yg = os.path.join(_HERE, "yolo_gate")
            if yg not in sys.path:
                sys.path.insert(0, yg)
            from bench_yolo import make_backend, letterbox, decode
            self.model = None
            self.backend = make_backend(weights, threads, delegate)
            self._letterbox, self._decode = letterbox, decode
            # imgsz is fixed in the export; NMS iou 0.5 = Ultralytics 8.4's predict default (0.7 is its
            # val default), so the boxes match the .pt's
            print(f"[cnn] {weights}: {self.backend.desc} (box model, no Ultralytics; --imgsz ignored)")
            return
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("ultralytics not installed: pip install ultralytics "
                     "(or export the model and add a loader here)")
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        print(f"[cnn] {weights} task={self.model.task} classes={self.model.names}")

    def __call__(self, bgr):
        if self.model is None:
            H, W = bgr.shape[:2]
            blob, r, left, top = self._letterbox(bgr, self.backend.size)
            raw = self.backend(blob)
            if not getattr(self, "_checked", False):
                # Same frame twice must give the same output. The Mac's GPU (Apple OpenCL) did not
                # (2026-11-18) and produced junk boxes; refuse to record a run on such a backend.
                spread = float(np.abs(self.backend(blob) - raw).max())
                if spread > 1e-2:
                    sys.exit(f"[cnn] the model's output changes run to run on this backend (max difference "
                             f"{spread:.3g}): not trustworthy. Use --delegate cpu, or an .onnx model.")
                self._checked = True
            out = []
            for x1, y1, x2, y2, score, _ in self._decode(raw, r, left, top, self.conf, self.iou):
                x1, x2 = np.clip([x1, x2], 0, W)            # Ultralytics clips boxes to the image too
                y1, y2 = np.clip([y1, y2], 0, H)
                out.append((np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64), score, "bbox"))
            return out
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        n = 0 if r.boxes is None else len(r.boxes)
        for i in range(n):
            score = float(r.boxes.conf[i])
            if r.keypoints is not None and r.keypoints.xy.shape[1] >= 4:
                kp = r.keypoints.xy[i].cpu().numpy()[:4].astype(np.float64)
                out.append((kp, score, "kpts"))
            elif r.masks is not None:
                m = (r.masks.data[i].cpu().numpy() > 0.5).astype(np.uint8)
                m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    out.append((quad_from_contour(max(cnts, key=cv2.contourArea)), score, "mask"))
            else:
                x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy().astype(np.float64)
                out.append((np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), score, "bbox"))
        return out


class TyeGateCNN:
    """Tye's NumPy gate CNN (EGN1/gate_cnn). Nearest gate only, OUTER corners
    (1.9 m on the course gates -> pass --gate-side 1.9).

    The net expects a ~5:3 frame; the 4:3 VOXL frame is centre-cropped to 5:3
    and corners shifted back. Every raw detection is returned; `src` says
    whether it passed Tye's good_detection() ("cnn") or not ("cnn-rej"), so
    the overlay shows rejects in red and only accepted ones get PnP.
    good_detection's colour checks assume the purple gate colour."""

    def __init__(self, cnn_dir, conf_min, refine, color_checks):
        sys.path.insert(0, cnn_dir)
        import detector as D
        self.D = D
        self.cnn = D.GateCNN(os.path.join(cnn_dir, "gate_cnn.npz"))
        self.conf_min, self.refine, self.color_checks = conf_min, refine, color_checks
        print(f"[cnn] Tye gate CNN from {cnn_dir} (conf_min {conf_min}, refine {refine}, "
              f"colour checks {color_checks})")

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        ch = min(H, int(round(W * 3 / 5)))
        y0 = (H - ch) // 2
        crop = bgr[y0:y0 + ch]
        c, p = self.cnn.detect(crop)
        D = self.D
        if self.color_checks:
            ok = D.good_detection(crop, c, p, conf_min=self.conf_min)
        else:
            sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
            ok = bool(p.min() > self.conf_min and sides.min() > 0.04 * W
                      and sides.min() / sides.max() > 0.3 and D.fully_in_view(c, crop.shape))
        if ok and self.refine:
            c = D.refine_with_colour(crop, c)
        if not ok and p.min() < 0.5 * self.conf_min:
            return []                              # nothing there: don't clutter the overlay
        c = c + [0, y0]
        return [(c, float(p.min()), "cnn" if ok else "cnn-rej")]


class ColorDetector:
    def __init__(self, lo, hi, min_area, close_px=0):
        from color_gate_detector import detect_gates_color
        self.fn, self.lo, self.hi, self.min_area = detect_gates_color, lo, hi, min_area
        self.close_px = close_px

    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return [(c, 1.0, "color") for c in self.fn(rgb, self.lo, self.hi, self.min_area, close_px=self.close_px)]


class HybridDetector:
    """CNN box first, then the gate OPENING's corners searched only inside it.

    The box finds the gate (robust to lighting / partial occlusion / look-alikes); the
    opening's corners give PnP the real geometry at any roll (a 45 deg diamond's bbox is
    ~1.4x the gate). Inside the box: color mask (close kernel scaled with the box, pipe ~
    1/36 of the gate, so small far gates are not filled in) -> largest hole -> convex hull
    (hands / joints put bumps on it) -> approxPolyDP with growing epsilon until 4 corners.
    No usable opening -> the bbox fallback ("bbox"), whose range assumes a facing,
    unrolled gate; the main loop drops it if its PnP reprojection is poor.

    Room brightness (adaptive=True): where a bar sits in front of a bright window or ceiling
    light, the camera exposes for the light and the bar comes out dark and dull, with its hue
    slipping past red (seen on the real gate: H 170-180, S 55-90, V 60-80 against H 0-12,
    S >= 80). The ring then has a gap, there is no hole, and the frame drops to "bbox". So when
    the fixed color band finds no opening, a second pass ("light" in .pass_counts) retries with:
      - the hue band centered on the gate's own color in THIS box (from the pixels the fixed
        band did accept), +-hue_tol, across the red/magenta wrap at 180;
      - lower saturation / brightness floors (s_min, v_min), with contrast evened out (CLAHE
        on V) so a dim room's gate is not lost either;
      - hysteresis: those weaker pixels count only if they touch the confident ring, so walls,
        skin and floor elsewhere in the box can't join it;
      - glare: a small washed-out (near white) patch touching the ring joins it; a big bright
        area (a window behind the gate) does not;
      - only pieces that close or enlarge the color-band ring's opening are added (a bump
        into the opening is not), and the ring's existing edges are kept, so corners and range match the
        color-band pass (median 1-2 cm apart on the saved real frames).
    Frames the fixed band already handles are unchanged; the result passes the same area,
    center and (in the main loop) PnP checks.
    """

    def __init__(self, cnn, lo, hi, pad=0.12, min_hole_frac=0.2, adaptive=True,
                 hue_tol=20, s_min=40, v_min=25):
        from color_gate_detector import gate_mask
        self.cnn, self.mask_fn, self.lo, self.hi = cnn, gate_mask, lo, hi
        self.pad, self.min_hole_frac = pad, min_hole_frac
        self.adaptive, self.hue_tol, self.s_min, self.v_min = adaptive, hue_tol, s_min, v_min
        self.pass_counts = {"color": 0, "light": 0, "none": 0}

    def _light_mask(self, rgb, strict, close):
        """The brightness-tolerant mask described in the class docstring (before the close)."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
        strong = strict > 0
        if strong.sum() >= 30:      # the gate's own hue in this box (circular mean over 0..180)
            ang = h[strong] * (np.pi / 90)
            hc = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
        else:                       # too dark for the fixed band to find anything: its center
            hc = ((self.lo[0] + self.hi[0]) / 2) % 180 if self.lo[0] <= self.hi[0] else \
                ((self.lo[0] + self.hi[0] + 180) / 2) % 180
        dh = np.abs(h - hc)
        dh = np.minimum(dh, 180 - dh)
        v_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(v)
        weak = (dh <= self.hue_tol) & (s >= self.s_min) & (np.maximum(v, v_eq) >= self.v_min)
        if strong.any():            # hysteresis: keep weak pixels connected to the confident ring
            n, lab = cv2.connectedComponents(weak.astype(np.uint8) | strong.astype(np.uint8), connectivity=8)
            keep = np.zeros(n, bool)
            keep[np.unique(lab[strong])] = True
            keep[0] = False
            ring = keep[lab]
        else:
            ring = weak
        # Glare washing the bar out toward white: a washed-out patch that TOUCHES the ring joins it,
        # if it is small (a light's bloom over a corner). A big bright area (a window behind the
        # gate) stays out. A patch reaching into the opening only dents the hole, which the convex
        # hull and the middle-60 % side lines in _quad/_line_corners ignore.
        washed = ((v >= 200) & (s < 80)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(washed, connectivity=8)
        if n > 1:
            touch = np.zeros(n, bool)
            touch[np.unique(lab[cv2.dilate(ring.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0])] = True
            touch[0] = False
            touch &= st[:, cv2.CC_STAT_AREA] <= (0.25 * min(rgb.shape[:2])) ** 2
            ring |= touch[lab]
        m = ring.astype(np.uint8) * 255
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)) if close > 0 else m

    def _opening(self, rgb, close, ok=lambda q: True):
        """Opening corners in the crop: the fixed color band first, then (adaptive) the light pass.
        A pass counts only if its quad passes ok(); otherwise the next pass is tried."""
        base = self.mask_fn(rgb, self.lo, self.hi, close)
        q = self._quad(base)
        if q is not None and ok(q):
            self.pass_counts["color"] += 1
            return q
        if self.adaptive:
            strict = self.mask_fn(rgb, self.lo, self.hi, 0)
            light = self._light_mask(rgb, strict, close)
            # Only FILL THE GAPS of the color-band ring. (a) Near the existing ring its edges are
            # kept as they were: the looser band also takes in the bar's shaded edges, which
            # thickens it and shrinks the opening (~4 % of the gate on real frames). (b) A new piece
            # is kept only if it closes or enlarges the opening. A piece that shrinks it is a bump
            # (a reddish patch inside the opening, a hand), and at a corner it cut the corner off
            # (24 px on a real 40 deg frame before this rule).
            k = np.ones((max(3, close // 2) | 1,) * 2, np.uint8)
            if cv2.countNonZero(base) < 30:      # nothing to bridge (a very dark room): the light mask
                m = light
            else:
                add = ((light > 0) & ~(cv2.dilate(base, k) > 0)).astype(np.uint8)
                n, lab, st, _ = cv2.connectedComponentsWithStats(add, connectivity=8)
                m = base
                best = self._hole_area(m)
                for i in sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:20]:
                    if st[i, cv2.CC_STAT_AREA] < 10:
                        break
                    m2 = m | (lab == i).astype(np.uint8) * 255
                    if close > 0:
                        m2 = cv2.morphologyEx(m2, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
                    a2 = self._hole_area(m2)
                    if a2 > best + 1:
                        m, best = m2, a2
            q = self._quad(m)
            if q is not None and ok(q):
                self.pass_counts["light"] += 1
                return q
        self.pass_counts["none"] += 1
        return None

    @staticmethod
    def _hole_area(m):
        """Area of the mask's largest hole (0 if the ring is not closed)."""
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return 0.0
        return max([cv2.contourArea(c) for c, h in zip(cnts, hier[0]) if h[3] != -1], default=0.0)

    def _quad(self, m):
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hier is None:
            return None
        holes = [c for c, h in zip(cnts, hier[0]) if h[3] != -1]
        if not holes:
            return None
        hole = max(holes, key=cv2.contourArea)
        hull = cv2.convexHull(hole)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.04, 0.06, 0.08, 0.10):
            q = cv2.approxPolyDP(hull, eps * peri, True)
            if len(q) == 4:
                return self._line_corners(hole.reshape(-1, 2).astype(np.float64), q.reshape(4, 2).astype(np.float64))
            if len(q) < 4:
                break
        return None

    @staticmethod
    def _line_corners(pts, q):
        """Corners as intersections of lines fitted to the MIDDLE 60 % of each side.

        The close kernel rounds the hole's corners (by ~20 px for a 31 px kernel on a 45 deg
        roll) and hands put bumps on its sides; a RANSAC line (2 px inliers) refit on its
        inliers ignores both. Falls back to the polygon corner when a side has too few points.
        """
        rng = np.random.default_rng(0)
        lines = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            d = b - a
            L = np.linalg.norm(d)
            if L < 1:
                return q
            u = d / L
            rel = pts - a
            t = rel @ u
            off = np.abs(rel @ np.array([-u[1], u[0]]))
            sel = pts[(t > 0.2 * L) & (t < 0.8 * L) & (off < max(4.0, 0.06 * L))]
            if len(sel) < 5:
                return q
            best = None
            for _ in range(60):
                i1, i2 = rng.choice(len(sel), 2, replace=False)
                v = sel[i2] - sel[i1]
                nv = np.linalg.norm(v)
                if nv < 1e-6:
                    continue
                n = np.array([-v[1], v[0]]) / nv
                inl = np.abs((sel - sel[i1]) @ n) < 2.0
                if best is None or inl.sum() > best.sum():
                    best = inl
            if best is None or best.sum() < 5:
                return q
            vx, vy, x0, y0 = cv2.fitLine(sel[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        out = []
        for i in range(4):
            (p1, d1), (p2, d2) = lines[i - 1], lines[i]          # sides meeting at corner i
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) < 1e-6:
                return q
            s = np.linalg.solve(A, p2 - p1)
            out.append(p1 + s[0] * d1)
        out = np.array(out)
        return out if np.linalg.norm(out - q, axis=1).max() < 0.25 * np.linalg.norm(q[2] - q[0]) else q

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = []
        for box, score, src in self.cnn(bgr):
            if src != "bbox":
                out.append((box, score, src))
                continue
            (x0, y0), (x1, y1) = box.min(0), box.max(0)
            bw, bh = x1 - x0, y1 - y0
            cx0, cy0 = int(max(x0 - self.pad * bw, 0)), int(max(y0 - self.pad * bh, 0))
            cx1, cy1 = int(min(x1 + self.pad * bw, W)), int(min(y1 + self.pad * bh, H))
            def ok(q, cx0=cx0, cy0=cy0, x0=x0, y0=y0, x1=x1, y1=y1, bw=bw, bh=bh):
                c = q.mean(0) + [cx0, cy0]
                return (cv2.contourArea(q.astype(np.float32)) >= self.min_hole_frac * bw * bh
                        and x0 <= c[0] <= x1 and y0 <= c[1] <= y1)
            q = self._opening(rgb[cy0:cy1, cx0:cx1], int(np.clip(0.08 * max(bw, bh), 5, 31)), ok)
            if q is not None:
                q = q + [cx0, cy0]
            out.append((q, score, "yolo+color") if q is not None else (box, score, "bbox"))
        return out


# ------------------------------------------------------------------------ overlay

def draw(img, dets, lens, gate_side, fps, uncalibrated, label):
    for d in dets:
        c = d["corners_img"].astype(int)
        col = (0, 0, 255) if d["src"].endswith("-rej") else (0, 255, 255)
        cv2.polylines(img, [c.reshape(-1, 1, 2)], True, col, 2)
        if d["det"] is None:
            cv2.putText(img, f"{d['src']} conf {d['score']:.2f}", tuple(c.min(axis=0) + [0, -8]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        for k, p in enumerate(c):
            cv2.circle(img, tuple(p), 4, (0, 255, 255), -1)
            cv2.putText(img, str(k), tuple(p + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        g = d["det"]
        if g is None:
            continue
        rep = lens.to_image(project_gate(g.T_cam_gate, lens.intr, d.get("side", gate_side))).astype(int)
        cv2.polylines(img, [rep.reshape(-1, 1, 2)], True, (0, 255, 0), 1)
        # gate normal from centre, 0.5 m long
        T = g.T_cam_gate
        ctr = T[:3, 3]
        pts3 = np.array([ctr, ctr + 0.5 * T[:3, 2]])
        pp, _ = cv2.projectPoints(pts3, np.zeros(3), np.zeros(3), lens.intr.K, np.zeros(5))
        pp = lens.to_image(pp.reshape(-1, 2)).astype(int)
        cv2.arrowedLine(img, tuple(pp[0]), tuple(pp[1]), (255, 0, 255), 2)
        x, y, z = ctr
        txt = [f"{d['src']} {d['score']:.2f}  range {g.range_m:.2f} m",
               f"xyz {x:+.2f} {y:+.2f} {z:+.2f}  reproj {g.reprojection_error_px:.1f}px"]
        org = c.min(axis=0)
        for k, t in enumerate(txt):
            yy = max(20, org[1] - 28 + 18 * k)
            cv2.putText(img, t, (org[0], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, t, (org[0], yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    hud = f"{label}  {fps:4.1f} fps  gates {sum(d['det'] is not None for d in dets)}"
    cv2.putText(img, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(img, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
    if uncalibrated:
        cv2.putText(img, "UNCALIBRATED - range not trustworthy", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return img


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080/video_raw/hires_front_small_color")
    ap.add_argument("--detector", choices=["tye", "cnn", "color", "hybrid"], default="tye")
    ap.add_argument("--model", help="--detector cnn/hybrid: Ultralytics weights (.pt), or an exported "
                    "box model (.onnx / .tflite) run without Ultralytics (the drone's container)")
    ap.add_argument("--delegate", choices=["cpu", "gpu"], default="cpu",
                    help=".tflite model: CPU (XNNPACK) or the VOXL 2's GPU (OpenCL, libgate_tflite)")
    ap.add_argument("--threads", type=int, default=0, help=".onnx/.tflite model: CPU threads; 0 = default")
    ap.add_argument("--cnn-dir", default=os.path.join(os.path.dirname(os.path.dirname(_HERE)), "gate_cnn"),
                    help="Tye's gate_cnn folder for --detector tye")
    ap.add_argument("--cnn-conf", type=float, default=0.45)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--no-color-checks", action="store_true",
                    help="skip good_detection's purple-colour checks (non-purple real gate)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="cnn: torch device, e.g. mps / cpu")
    ap.add_argument("--bbox-max-reproj", type=float, default=15.0,
                    help="drop a bbox-only fix whose PnP reprojection exceeds this (px)")
    ap.add_argument("--bbox-side", type=float, default=0.9144,
                    help="bbox-only CNN: the box is the gate's OUTER square (m); PnP on its corners "
                         "assumes the gate faces the camera (range ok, tilt not)")
    ap.add_argument("--hsv-lo", type=int, nargs=3, default=None)
    ap.add_argument("--hsv-hi", type=int, nargs=3, default=None)
    ap.add_argument("--no-light-pass", action="store_true",
                    help="hybrid: only the fixed --hsv-lo/--hsv-hi band (no retry for backlit / glare / dim bars)")
    ap.add_argument("--min-area", type=float, default=400)
    ap.add_argument("--close-px", type=int, default=0,
                    help="color: morphological close (px) to bridge gaps, e.g. tape at the real gate's joints")
    ap.add_argument("--gate-side", type=float, required=True,
                    help="inner opening side length in metres (the 4 corners PnP sees)")
    ap.add_argument("--calib", help="OpenCV yaml intrinsics for this camera")
    ap.add_argument("--hfov-deg", type=float, default=100.0,
                    help="pinhole fallback when --calib is absent (plumbing only)")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds; 0 = until Ctrl-C")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--show", action="store_true", help="also open a live preview window")
    ap.add_argument("--mavlink", default=None,
                    help="also record PX4's pose (LOCAL_POSITION_NED + ATTITUDE_QUATERNION) to px4_pose.csv, "
                         "e.g. udpin:127.0.0.1:14602 behind vision/mavlink_tee.py (needs pymavlink: "
                         "PYTHONPATH=/repo/.pylibs in the drone's container)")
    ap.add_argument("--serve-port", type=int, default=0,
                    help="also serve the live overlay over HTTP on this port (0 = off): open "
                         "http://<drone-ip>:<port>/ in a browser on the drone's network")
    ap.add_argument("--dry-run", action="store_true", help="no detector: test feed + video only")
    a = ap.parse_args(argv)

    os.makedirs(a.out_dir, exist_ok=True)
    reader = MjpegReader(a.url)

    seq, frame = 0, None
    t_wait = time.time()
    while frame is None:
        if reader.error:
            sys.exit(f"feed error: {reader.error}  (laptop over USB: is `adb forward tcp:8080 tcp:80` up? "
                     f"Wi-Fi: --url http://<drone-ip>/...; on the drone: http://localhost/...)")
        if time.time() - t_wait > 10:
            sys.exit("no frame in 10 s")
        seq, _, frame = reader.latest(seq)
        time.sleep(0.01)
    H, W = frame.shape[:2]
    print(f"[feed] {a.url}  {W}x{H}")

    if a.calib:
        K, D, fe, csize = load_calib(a.calib)
        lens = Lens(K, D, fe, csize, (W, H), calibrated=True)
        print(f"[calib] {a.calib} fisheye={fe} fx={lens.K[0,0]:.1f} D={D.round(4).tolist()}")
    else:
        i = CameraIntrinsics.from_horizontal_fov(W, H, a.hfov_deg)
        lens = Lens(i.K, np.zeros(5), False, (0, 0), (W, H), calibrated=False)
        print(f"[calib] NONE: ideal pinhole at hFOV {a.hfov_deg} deg -- ranges are NOT trustworthy")

    if a.dry_run:
        detector, label = (lambda bgr: []), "dry-run"
    elif a.detector == "tye":
        detector = TyeGateCNN(a.cnn_dir, a.cnn_conf, not a.no_refine, not a.no_color_checks)
        label = "Tye CNN"
    elif a.detector == "cnn":
        if not a.model:
            sys.exit("--detector cnn needs --model <weights>")
        detector, label = CnnDetector(a.model, a.conf, a.imgsz, a.device, a.delegate, a.threads), \
            f"CNN {os.path.basename(a.model)}"
    elif a.detector == "hybrid":
        if not a.model:
            sys.exit("--detector hybrid needs --model <weights>")
        detector = HybridDetector(CnnDetector(a.model, a.conf, a.imgsz, a.device, a.delegate, a.threads),
                                  tuple(a.hsv_lo or (0, 80, 50)), tuple(a.hsv_hi or (12, 255, 255)),
                                  adaptive=not a.no_light_pass)
        label = f"hybrid {os.path.basename(a.model)}"
    else:
        from color_gate_detector import MAGENTA_HSV_LO, MAGENTA_HSV_HI
        detector = ColorDetector(tuple(a.hsv_lo or MAGENTA_HSV_LO),
                                 tuple(a.hsv_hi or MAGENTA_HSV_HI), a.min_area, a.close_px)
        label = "color"

    vid_path = os.path.join(a.out_dir, "overlay.mp4")
    raw_dir = os.path.join(a.out_dir, "raw_jpg")
    os.makedirs(raw_dir, exist_ok=True)
    # (t, JPEG bytes of the annotated frame) -- written at the measured rate at the end.
    # Kept JPEG-encoded: raw BGR at 1024x768 is ~2.4 MB/frame (~6 GB for 2400 frames).
    frames = []
    csv_f = open(os.path.join(a.out_dir, "detections.csv"), "w", newline="")
    wr = csv.writer(csv_f)
    wr.writerow(["frame", "t_wall", "det_idx", "src", "score", "range_m", "x_m", "y_m", "z_m",
                 "nx", "ny", "nz", "reproj_px", "c0x", "c0y", "c1x", "c1y", "c2x", "c2y", "c3x", "c3y"])

    pose_log = None
    if a.mavlink:
        pose_log = Px4PoseLogger(a.mavlink, os.path.join(a.out_dir, "px4_pose.csv"))
        print(f"[px4] recording PX4's pose from {a.mavlink} to {a.out_dir}/px4_pose.csv", flush=True)

    server = None
    if a.serve_port:
        server = OverlayServer(a.serve_port)
        print(f"[serve] live overlay on port {a.serve_port}: http://<drone-ip>:{a.serve_port}/", flush=True)

    t0, n, last_t, fps, n_det = time.time(), 0, None, 0.0, 0
    try:
        while a.duration <= 0 or time.time() - t0 < a.duration:
            if reader.error:
                print(f"[feed] error: {reader.error}")
                break
            seq, tf, frame = reader.latest(seq)
            if frame is None:
                time.sleep(0.003)
                continue
            raw = frame.copy()
            dets = []
            for corners, score, src in detector(frame):
                corners_img = order_corners(np.asarray(corners, float).reshape(4, 2))
                side = a.bbox_side if src == "bbox" else a.gate_side
                g = None if src.endswith("-rej") else estimate_gate_pose(
                    lens.to_pinhole(corners_img), lens.intr, gate_side=side, assume_ordered=True)
                if g is not None and src == "bbox" and g.reprojection_error_px > a.bbox_max_reproj:
                    g, src = None, "bbox-rej"     # box is not a facing square (rolled, partial, look-alike)
                dets.append({"corners_img": corners_img, "det": g, "score": score, "src": src, "side": side})
                row = [n, f"{tf:.3f}", len(dets) - 1, src, f"{score:.3f}"]
                if g is not None:
                    T = g.T_cam_gate
                    row += [f"{g.range_m:.3f}", *[f"{v:.3f}" for v in T[:3, 3]],
                            *[f"{v:.3f}" for v in T[:3, 2]], f"{g.reprojection_error_px:.2f}"]
                else:
                    row += [""] * 8
                row += [f"{v:.1f}" for v in corners_img.ravel()]
                wr.writerow(row)
            n_det += any(d["det"] is not None for d in dets)
            if last_t is not None:
                fps = 0.9 * fps + 0.1 / max(tf - last_t, 1e-3) if fps else 1.0 / max(tf - last_t, 1e-3)
            last_t = tf
            out = draw(frame, dets, lens, a.gate_side, fps, not lens.calibrated, label)
            frames.append((tf, cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]))
            if server:
                server.publish(frames[-1][1])
                server.publish_dets(tf, n, dets)
            cv2.imwrite(os.path.join(raw_dir, f"{n:05d}.jpg"), raw)   # every frame: re-run offline
            if a.show:
                cv2.imshow("gate test", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
            if n % 30 == 0:
                best = min((d["det"].range_m for d in dets if d["det"]), default=None)
                px4 = ""
                if pose_log is not None:
                    if pose_log.error:
                        px4 = f"  px4: ERROR {pose_log.error}"
                    elif pose_log.latest is None or time.time() - pose_log.latest[0] > 1.0:
                        px4 = "  px4: NO POSE (is mavlink_tee.py running?)"
                    else:
                        _, px, py, pz = pose_log.latest
                        px4 = f"  px4 NED ({px:+.2f}, {py:+.2f}, {pz:+.2f})"
                print(f"[run] {n} frames  {fps:.1f} fps  with-gate {n_det}"
                      + (f"  nearest {best:.2f} m" if best else "") + px4, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        if server:
            server.stop()
        if pose_log is not None:
            pose_log.stop()
            print(f"[px4] {pose_log.n} PX4 poses -> {a.out_dir}/px4_pose.csv", flush=True)
        csv_f.close()
        if frames:
            span = frames[-1][0] - frames[0][0]
            rate = (len(frames) - 1) / span if span > 0 else 15.0
            vw = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), rate, (W, H))
            for _, jpg in frames:
                vw.write(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
            vw.release()
            print(f"[done] {len(frames)} frames @ {rate:.1f} fps, {n_det} with a gate -> {vid_path}")
            if isinstance(detector, HybridDetector):
                pc = detector.pass_counts
                print(f"[done] gate openings: {pc['color']} by the color band, {pc['light']} needed the "
                      f"brightness pass, {pc['none']} not found (bbox only)")
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
