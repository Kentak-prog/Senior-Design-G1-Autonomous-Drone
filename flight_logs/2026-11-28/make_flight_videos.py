"""
Labeled videos of the 2026-11-28 flights, from the drone camera's raw frames (vision/live_gate_test.py runs)
and PX4's onboard logs. No title cards: everything is in the header bar on each frame.

Header bar:
  line 1  the flight and how it ended
  line 2  time from arming, PX4 flight mode, PX4's height estimate, the rangefinder
  line 3  distance to the gate as the drone estimated it:
            camera  - the camera's own range to the gate (corner fix if there is one, else box-only)
            planned - from PX4's position to the gate the flight script placed (test_gates.json), when the
                      flight had one
Gate fixes are drawn on the image: green = corner fix, orange = box only.

Camera time (t_wall, the drone's clock) is matched to PX4 time (time since boot) with the camera run's
px4_pose.csv, which logs both for every PX4 position message.

Usage (from this folder): python make_flight_videos.py [flight_id ...]   (default: all with frames)
            python make_flight_videos.py --spans     (camera frames each flight needs)
Frames are expected in <camera run>/raw_jpg/ (pulled from /data/repo/vision/live_runs/<run>/raw_jpg).
Output: videos/<id>.mp4 (git-ignored).
"""

import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
from pyulog import ULog

HERE = os.path.dirname(os.path.abspath(__file__))
NAV = {0: "Manual", 1: "Altitude", 2: "Position", 4: "Hold", 5: "Return", 12: "Descend", 14: "Offboard",
       15: "Stabilized", 18: "Land"}

# id: (PX4 log, camera run folder, title, how it ended, gates json or None)
FLIGHTS = {
    "01_takeoff_aborted_fell_kill_2055": (
        "px4_logs/20_55_47.ulg", "one_gate_cam_01",
        "20:55 takeoff to 2 m (old settings)",
        "ABORTED 3.4 s, Hold rejected -> Land; dropped from ~2.4 m at ~11 s; kill switch on the ground", None),
    "03_takeoff_aborted_gate_refused_kill_2058": (
        "px4_logs_clock_reset/20_58_59.ulg", "one_gate_cam_02",
        "20:58 takeoff + gate attempts",
        "takeoff ABORTED 19 s -> Position; gate runs REFUSED by camera check; kill switch in the air ~1.1 m",
        "one_gate_02/test_gates.json"),
    "04_gate_passed_caught_kill_2120": (
        "one_gate_03_success/px4_logs/21_19_59.ulg", "one_gate_03_success/camera",
        "21:20 gate run one_gate_03",
        "GATE PASSED dead center; caught by hand, then kill switch at ~1.9 m",
        "one_gate_03_success/one_gate_03/test_gates.json"),
}


def load_ulog(path):
    u = ULog(path, ["vehicle_status", "vehicle_local_position", "distance_sensor"])
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    st = d["vehicle_status"]
    ts = st["timestamp"] / 1e6
    arm = st["arming_state"] == 2
    ta, td = ts[np.argmax(arm)], ts[len(arm) - 1 - np.argmax(arm[::-1])]
    lp, ds = d["vehicle_local_position"], d["distance_sensor"]
    tl = lp["timestamp"] / 1e6
    z0 = float(np.interp(ta, tl, lp["z"]))
    enu = np.stack([lp["y"], lp["x"], -lp["z"]], 1)        # NED -> ENU, the frame test_gates.json uses
    return {"ta": ta, "td": td, "ts": ts, "nav": st["nav_state"], "tl": tl, "up": -(lp["z"] - z0), "enu": enu,
            "tr": ds["timestamp"] / 1e6, "rng": ds["current_distance"]}


def camera_clock(run_dir):
    """t_wall = boot_s + offset, from px4_pose.csv (median over all rows)."""
    rows = list(csv.DictReader(open(os.path.join(run_dir, "px4_pose.csv"))))
    off = [float(r["t_wall"]) - float(r["time_boot_ms"]) / 1000.0 for r in rows if r["time_boot_ms"]]
    return float(np.median(off))


def frame_times(run_dir):
    """frame -> t_wall from detections.csv (only frames with a detection are listed: interpolate)."""
    fr, tw = {}, {}
    for r in csv.DictReader(open(os.path.join(run_dir, "detections.csv"))):
        fr.setdefault(int(r["frame"]), []).append(r)
        tw[int(r["frame"])] = float(r["t_wall"])
    k = np.array(sorted(tw))
    return fr, k, np.array([tw[i] for i in k])


def frames_for(flight_id, pad_s=3.0):
    """(camera run dir, first frame, last frame) covering the armed period, or None."""
    ulog, cam = FLIGHTS[flight_id][:2]
    run = os.path.join(HERE, cam)
    if not os.path.exists(os.path.join(run, "px4_pose.csv")):
        return None
    L = load_ulog(os.path.join(HERE, ulog))
    off = camera_clock(run)
    _, k, tw = frame_times(run)
    t0, t1 = L["ta"] + off - pad_s, L["td"] + off + pad_s
    if t1 < tw[0] or t0 > tw[-1]:
        return None
    fps = (k[-1] - k[0]) / (tw[-1] - tw[0])
    f0 = int(np.interp(t0, tw, k, left=k[0] - (tw[0] - t0) * fps))
    f1 = int(np.interp(t1, tw, k, right=k[-1] + (t1 - tw[-1]) * fps))
    return run, max(0, f0), f1


def gate_center(path):
    if not path:
        return None
    g = json.load(open(os.path.join(HERE, path)))["gates"][0]
    return np.array([g["x"], g["y"], g["z"]])


def text(im, s, y, color, size=0.6):
    cv2.putText(im, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def render(flight_id, fps_out=14, step=1):
    ulog, cam, title, ending, gates = FLIGHTS[flight_id]
    span = frames_for(flight_id)
    if span is None:
        print(f"{flight_id}: no camera frames cover this flight")
        return None
    run, f0, f1 = span
    files = [f for f in sorted(glob.glob(os.path.join(run, "raw_jpg", "*.jpg")))
             if f0 <= int(os.path.basename(f)[:5]) <= f1][::step]
    if not files:
        print(f"{flight_id}: frames {f0}-{f1} not pulled into {run}/raw_jpg")
        return None
    L = load_ulog(os.path.join(HERE, ulog))
    gc = gate_center(gates)
    off = camera_clock(run)
    dets, k, tw = frame_times(run)
    h, w = cv2.imread(files[0]).shape[:2]
    os.makedirs(os.path.join(HERE, "videos"), exist_ok=True)
    path = os.path.join(HERE, "videos", flight_id + ".mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))
    fps_cam = (k[-1] - k[0]) / (tw[-1] - tw[0])
    last_cam = None                                   # (range, src, frame) of the newest gate fix
    for f in files:
        n = int(os.path.basename(f)[:5])
        im = cv2.imread(f)
        tb = float(np.interp(n, k, tw, left=tw[0] - (k[0] - n) / fps_cam, right=tw[-1] + (n - k[-1]) / fps_cam)) - off
        armed = L["ta"] <= tb <= L["td"]
        mode = NAV.get(int(L["nav"][max(0, np.searchsorted(L["ts"], tb) - 1)]), "?") if armed else "DISARMED"
        up = float(np.interp(tb, L["tl"], L["up"]))
        rng = float(np.interp(tb, L["tr"], L["rng"]))
        best = None
        for r in dets.get(n, []):
            try:
                pts = np.array([[float(r[f"c{i}x"]), float(r[f"c{i}y"])] for i in range(4)], np.int32)
            except ValueError:
                pts = None
            corner = r["src"] == "yolo+color"
            if pts is not None:
                cv2.polylines(im, [pts.reshape(-1, 1, 2)], True, (0, 255, 0) if corner else (0, 165, 255), 2)
            try:
                rg = float(r["range_m"])
            except ValueError:
                continue
            if best is None or (corner and best[1] != "corner fix"):
                best = (rg, "corner fix" if corner else "box only")
        if best is not None:
            last_cam = (best[0], best[1], n)
        cv2.rectangle(im, (0, 0), (w, 92), (0, 0, 0), -1)
        text(im, f"{title}  |  {ending}", 24, (0, 220, 255), 0.55)
        text(im, f"t={tb - L['ta']:+6.1f} s from arming   {mode}   PX4 height {up:+.2f} m   rangefinder {rng:.2f} m"
             + (f"   x{step}" if step > 1 else ""), 52, (255, 255, 255) if armed else (120, 120, 255))
        if last_cam is not None and n - last_cam[2] <= 7:            # fix no older than ~0.5 s
            cam_s = f"camera {last_cam[0]:.2f} m ({last_cam[1]})"
        else:
            cam_s = "camera: no gate fix"
        plan_s = ""
        if gc is not None and armed:
            p = L["enu"][max(0, np.searchsorted(L["tl"], tb) - 1)]
            plan_s = f"   |   planned gate (PX4 position) {float(np.linalg.norm(gc - p)):.2f} m"
        text(im, f"Gate distance: {cam_s}{plan_s}", 80, (180, 255, 180))
        out.write(im)
    out.release()
    print(f"{flight_id}: {len(files)} frames ({f0}-{f1}) -> {os.path.relpath(path, HERE)}")
    return path


if __name__ == "__main__":
    ids = sys.argv[1:] or list(FLIGHTS)
    if ids == ["--spans"]:
        for f2 in FLIGHTS:
            print(f2, frames_for(f2))
    else:
        for fid in ids:
            render(fid)
