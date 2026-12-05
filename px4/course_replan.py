"""
In-flight replanning for the real drone: the gate script (fly_min_snap_offboard.py --replan) keeps
correcting the course from the camera while it flies, and the min-snap path is replanned from the
current setpoint whenever a gate estimate moves.

Why: PX4's position on the Starling comes from optical flow and drifts (0.18-0.35 m over the 70% slalom
in Isaac on 2026-11-30, against a 0.43 m frame margin). The camera measures each gate RELATIVE to the
drone, so a gate fused into PX4's frame lands where the gate really is relative to the drifted
estimate, and a path through it goes through the real gate.

Pieces (Trajectory/, built and tested for the sim stack):
  gate_map.GateMap      the course map: the taped course as the prior, corrected by camera sightings
                        (Kalman on each center). The gates are fixed, but in PX4's DRIFTING frame they
                        appear to move slowly, so this module adds process noise (drift_rate_mps) to each
                        gate's covariance between updates, or the map would stop following after a few
                        sightings.
  replanner.Replanner   plans a min-snap window from the CURRENT REFERENCE state (continuous setpoints),
                        replans when a gate moves > pos_tol (0.05 m here), never in the last commit_dist m before a gate
                        (standoff + 0.8 m: before the approach point), checked both at the drone and where the new
                        plan would START (now + the follower's lead),
                        rejects absurd plans and keeps the old one if a replan fails.

Safety limits here (on top of the replanner's):
  - a camera fix is used only within cap_m (0.5 m) of a taped gate and within max_range_m (6 m);
    the nearest taped gate is the one it belongs to (no new gates)
  - after every update a gate is clamped to cap_m of its taped position, however the map drifts
  - gate normals stay the taped ones unless a sighting within normal_range_m (4 m) says otherwise

Camera geometry (as gate_from_camera in fly_min_snap_offboard.py): OpenCV camera frame (x right, y down,
z forward), lens CAMERA_AHEAD_OF_BODY_M ahead of PX4's body origin, camera aligned with the body. Each
fix is put in PX4's frame with the drone's position and roll/pitch/yaw AT THE IMAGE TIME (PoseHistory).
"""

import math
import time
from collections import deque

import numpy as np

CAMERA_AHEAD_OF_BODY_M = 0.071


def rot_ned_frd(roll, pitch, yaw):
    """Body FRD -> NED rotation (ZYX Euler, PX4's ATTITUDE angles)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def cam_to_frd(v):
    """OpenCV camera (x right, y down, z forward) -> body FRD (x forward, y right, z down)."""
    return np.array([v[2], v[0], v[1]], dtype=float)


def ned_to_enu_vec(v):
    return np.array([v[1], v[0], -v[2]], dtype=float)


def camera_fix_to_enu(det, pos_ned, roll, pitch, yaw_ned):
    """One /latest.json corner fix -> (gate center ENU, gate normal ENU or None, range m) in PX4's frame."""
    R = rot_ned_frd(roll, pitch, yaw_ned)
    p_cam = np.array([det["x_m"], det["y_m"], det["z_m"]], dtype=float)
    p_frd = cam_to_frd(p_cam) + np.array([CAMERA_AHEAD_OF_BODY_M, 0.0, 0.0])
    center = ned_to_enu_vec(np.asarray(pos_ned, dtype=float) + R @ p_frd)
    normal = None
    if all(k in det for k in ("nx", "ny", "nz")):
        n = ned_to_enu_vec(R @ cam_to_frd([det["nx"], det["ny"], det["nz"]]))
        n[2] = 0.0                                      # gates are upright: keep the horizontal facing
        if np.linalg.norm(n) > 1e-6:
            normal = n / np.linalg.norm(n)
    return center, normal, float(np.linalg.norm(p_cam))


class PoseHistory:
    """The drone's recent poses (time on the script's clock), to look up the pose at an image's time."""

    def __init__(self, keep_s=3.0):
        self.keep_s = keep_s
        self.buf = deque()

    def add(self, t, pos_ned, roll, pitch, yaw):
        self.buf.append((float(t), np.asarray(pos_ned, dtype=float).copy(), float(roll), float(pitch), float(yaw)))
        while self.buf and t - self.buf[0][0] > self.keep_s:
            self.buf.popleft()

    def at(self, t):
        """(pos_ned, roll, pitch, yaw) of the sample nearest t, or None if t is outside the history."""
        if not self.buf or t < self.buf[0][0] - 0.1 or t > self.buf[-1][0] + 0.1:
            return None
        best = min(self.buf, key=lambda s: abs(s[0] - t))
        return best[1], best[2], best[3], best[4]


class CourseReplanner:
    """The gate map + replanner for one pass through a taped (optionally camera-anchored) course.

    specs: manifest gate dicts in ENU (fly_min_snap_offboard.relative_course_specs / anchor_course).
    All times passed in are trajectory seconds on ONE clock (the gate script uses time_scale x wall time).
    """

    def __init__(self, specs, start_enu, heading_enu, v_max, a_max, standoff=1.0, finish_dist=1.5,
                 yaw_mode="next_gate", cap_m=0.5, max_range_m=6.0, normal_range_m=4.0, prior_sigma=0.3,
                 drift_rate_mps=0.02, commit_dist=None, min_interval=0.2, pos_tol=0.05, replan=True):
        from gate_path import Gate
        from gate_map import GateMap, gate_transform
        from replanner import Replanner
        self.cap, self.max_range, self.normal_range = cap_m, max_range_m, normal_range_m
        self.drift_rate = drift_rate_mps
        # No replans once the drone is within commit_dist of the next gate's plane. It must be BEYOND the
        # approach (pre) point, which sits `standoff` in front of the gate: with commit_dist == standoff (1.0) the
        # last replans came just as the drone reached the pre point, and on a sideways approach (the 70% slalom's
        # gate_1) the new plan stepped back sideways to it and nearly stopped at the gate (Isaac 2026-12-02:
        # setpoint 0.02 m/s, crossing at 0.08 m/s). Default: standoff + 0.8 m.
        commit_dist = standoff + 0.8 if commit_dist is None else commit_dist
        self.prior = []
        for g in specs:
            yaw = math.radians(g["yaw_deg"])
            c = np.array([g["x"], g["y"], g["z"]], dtype=float)
            self.prior.append(Gate(g["name"], gate_transform(c, [math.cos(yaw), math.sin(yaw), 0.0]),
                                   side=g.get("side", 0.8636)))
        self.map = GateMap(np.asarray(start_enu, dtype=float), prior=self.prior, prior_sigma=prior_sigma,
                           min_hits=1, allow_new_gates=False)
        self.replanner = Replanner(self.map, np.asarray(start_enu, dtype=float), float(heading_enu),
                                   v_max=v_max, a_max=a_max, laps=1, close_loop=False, horizon_gates=len(specs),
                                   commit_dist=commit_dist, min_interval=min_interval, replan=replan, pos_tol=pos_tol,
                                   search_yaw_rate=0.0, verbose=False, yaw_mode=yaw_mode,
                                   standoff=standoff, finish_dist=finish_dist)
        self.t_last_update = None
        self.n_used = self.n_far = self.n_off_course = 0
        self.replans = []                    # (t, reason, ms)

    # ------------------------------------------------------------------ camera
    def add_fixes(self, t, data, pose):
        """Fuse one /latest.json (corner fixes only) taken with the drone at pose = (pos_ned, roll, pitch, yaw).
        Returns how many fixes were used."""
        if pose is None or not data:
            return 0
        pos_ned, roll, pitch, yaw = pose
        drone_enu = ned_to_enu_vec(pos_ned)
        dets = []
        for d in data.get("detections", []):
            if d.get("src") != "yolo+color" or d.get("z_m") is None:
                continue
            c, n, rng = camera_fix_to_enu(d, pos_ned, roll, pitch, yaw)
            if rng > self.max_range:
                self.n_far += 1
                continue
            dist = [float(np.linalg.norm(c - g.center)) for g in self.prior]
            k = int(np.argmin(dist))
            if dist[k] > self.cap:
                self.n_off_course += 1
                continue
            normal = n if n is not None else self.prior[k].normal
            if normal @ self.prior[k].normal < 0:
                normal = -normal
            dets.append({"center": c, "normal": normal, "normal_reliable": n is not None and rng <= self.normal_range,
                         "center_std": np.nan, "normal_std": 10.0 if rng <= self.normal_range else 30.0,
                         "range": float(np.linalg.norm(c - drone_enu)), "side": self.prior[k].side})
        if not dets:
            return 0
        self._inflate(t)
        self.map.update(dets, t)
        self._clamp()
        self.n_used += len(dets)
        return len(dets)

    def _inflate(self, t):
        """Process noise: in PX4's drifting frame a gate appears to move by up to drift_rate m/s."""
        if self.t_last_update is not None and t > self.t_last_update:
            q = (self.drift_rate ** 2) * (t - self.t_last_update)
            for mg in self.map.gates:
                mg.P = mg.P + np.eye(3) * q
        self.t_last_update = t

    def _clamp(self):
        for mg, g in zip(self.map.gates, self.prior):
            off = mg.center - g.center
            dist = float(np.linalg.norm(off))
            if dist > self.cap:
                mg.center = g.center + off * (self.cap / dist)

    # ------------------------------------------------------------------ plans
    def update(self, t, est_enu, clock=None):
        """Gate passes + replanning. Returns the current replanner.Plan, and records each new one with its
        compute time (real CPU-wall ms, time.perf_counter, whatever clock the flight runs on)."""
        n = len(self.replanner.plans)
        t0 = time.perf_counter()
        self.replanner.update(t, np.asarray(est_enu, dtype=float))
        if len(self.replanner.plans) > n:
            ms = (time.perf_counter() - t0) * 1000.0
            p = self.replanner.plans[-1]
            self.replans.append((t, p.reason, ms))
        return self.replanner.plans[-1] if self.replanner.plans else None

    def first_plan(self, t, start_enu):
        """The plan from rest at the start (slow: optimizes the timing). Call before OFFBOARD."""
        return self.update(t, start_enu)

    def finished(self, t):
        return self.replanner.finished(t)

    def gate_offsets(self):
        """[(name, shift from the taped position (3,), n camera sightings)] for the report."""
        return [(mg.name, mg.center - g.center, mg.n_obs) for mg, g in zip(self.map.gates, self.prior)]
