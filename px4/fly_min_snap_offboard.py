"""
Fly the minimum-snap gate trajectory in Isaac Sim through PX4 OFFBOARD
(MAVLink position / velocity / acceleration / yaw setpoints). Stage 1 of
flying the course: PX4's own position controller tracks the min-snap
reference; the repo NMPC is not in the loop yet.

*** UNTESTED AGAINST THE CLUSTER. *** The planning, frame conversion,
setpoint generation and the whole OFFBOARD sequence are tested against a
fake PX4 (test_fly_min_snap_offboard.py); the real MAVLink link has not been
flown. Start slow (the defaults: 2 m/s, 2 m/s^2) and keep a hand on Ctrl-C,
which hands the drone to Position mode (PX4 holds where it is, the pilot can steer).

WHAT IT DOES:
    heartbeat -> live pose from LOCAL_POSITION_NED / ATTITUDE (the drone must
    already be hovering, e.g. after `commander takeoff`) -> plan min-snap
    from that pose through the TRUE gates in the manifest
    (Trajectory/gate_path.plan_gate_trajectory, unchanged) -> refuse if the
    plan misses a gate -> confirm -> stream hover setpoints, switch to
    OFFBOARD, hover --hover-s -> stream the trajectory at --rate Hz -> hold
    the end point --hover-s -> AUTO.LAND (--end land, the default: it lands
    itself where it stopped) or Position mode (--end hold: PX4 holds, sticks centered). Writes the plan, a per-tick
    setpoint/measurement log and a summary to --out-dir, and reports how the
    FLOWN path crossed each true gate.

SIM SLOWER THAN REAL TIME (--time-scale): Pegasus runs with PX4 lockstep
off, so PX4 and this script run on the wall clock while Isaac's physics may
run slower. On 2026-10-23 it ran at 0.42x real time: streamed on the wall
clock, the setpoint outran the drone and the run aborted at t=2.2 s with
1.5 m error. --time-scale S advances the trajectory at S x wall time
(velocity / acceleration feed-forward stay in sim units, which is what PX4
measures). After every run the measured sim speed ratio is printed; use it
as --time-scale for the next run.

HOLD = POSITION MODE: PX4's Hold (AUTO.LOITER) needs a GLOBAL position, which this drone never has indoors
(no GPS): it rejected every Hold request on 2026-11-28 (20_55_47.ulg, "temporarily rejected" x12). So
"hold" here means Position mode (main mode 3): it needs only the local position and the RC link, and with the
sticks centered PX4 holds where it is. If PX4 doesn't accept Position within 2 s (e.g. no RC), the script asks
for Land instead.

ABORTS (hold the measured position briefly, then Position mode): tracking
error above --max-error, PX4 leaving OFFBOARD (e.g. someone switched mode),
no LOCAL_POSITION_NED for --stale-s, or Ctrl-C.

WHERE TO RUN: inside the Isaac pod (the ros2-eval or px4-sitl container).
PX4 SITL only talks MAVLink on localhost ("MAVLink only on localhost" in the
PX4 console), and containers in one pod share localhost. Default connection
udpin:0.0.0.0:14540 is PX4 instance 0's offboard/API link.

DEPENDENCIES: numpy + OpenCV (already in ros2-eval via apt) and pymavlink
(`pip install pymavlink`; if pip ever tries to upgrade numpy, ABORT -- NumPy
2 breaks ROS Humble's cv_bridge, see vision/HANDOFF.md). pymavlink is
imported lazily so --plan-only and the tests run without it.

FRAMES: the manifest and the planner use Pegasus world = ENU (x east,
y north, z up). PX4 local is NED (x north, y east, z down; yaw from north,
clockwise). The two share an origin (measured 2026-10-01, see
vision/gate_error_eval/fly_gate_approach.py), so positions convert with
enu_to_ned / ned_to_enu and yaw with yaw_ned = pi/2 - yaw_enu.

REAL DRONE, ONE GATE (--gate-ahead; added 2026-11-24, tested only against FakePX4, NOT flown yet):
there is no gate manifest, so the gate is placed relative to where the drone hovers when the script
starts: the pilot hovers on a taped spot M metres in front of the gate, facing it squarely, at the
height of its center (--gate-dz if not). PX4's local frame comes from the VIO, so the plan is only
as good as that hover. --camera-url makes the script refuse unless live_gate_test.py (running with
--serve-port on the drone) sees the gate within --camera-tol of that spot. With a pilot on the RC:
the mode switch or the sticks (COM_RC_OVERRIDE) take over at any time.
    python3 px4/fly_min_snap_offboard.py --gate-ahead 3.0 --v-max 1 --a-max 1 --finish-dist 2 \
        --max-error 0.5 --camera-url http://192.168.8.1:8091/latest.json \
        --connection <the drone's MAVLink link> --out-dir px4_runs/single_gate_01
    # the same plan without PX4, to check it first:
    python3 px4/fly_min_snap_offboard.py --plan-only --gate-ahead 3.0 --start 0 0 1.5 --heading 0 \
        --v-max 1 --a-max 1 --finish-dist 2 --out-dir px4_runs/single_gate_plan

Examples (from the repo root, inside the pod):
    python3 px4/fly_min_snap_offboard.py --plan-only --start -0.05 -0.04 2.55 --heading -7.2
    python3 px4/fly_min_snap_offboard.py                      # plan from the live pose, confirm, fly
    python3 px4/fly_min_snap_offboard.py --v-max 3 --a-max 3  # faster, once the slow run is clean
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("vision", os.path.join("vision", "gate_error_eval"), "Trajectory", "control"):
    _p = os.path.join(REPO, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fly_gate_approach import (Vehicle, enu_to_ned, ned_to_enu,       # noqa: E402
                               MAV_FRAME_LOCAL_NED, MSG_ID_ATTITUDE, MSG_ID_LOCAL_POSITION_NED,
                               PX4_MAIN_OFFBOARD, MAV_MODE_FLAG_SAFETY_ARMED, TYPE_MASK_POS_VEL_YAW,
                               IGN_VX, IGN_VY, IGN_VZ, IGN_AX, IGN_AY, IGN_AZ, IGN_YAW_RATE)
from gate_path import gates_from_manifest, plan_gate_trajectory, gate_crossings   # noqa: E402
from trajectory_reference import TrajectoryReference                               # noqa: E402
from eval_isaac_gates import T_body_cam_usd_from_mount                            # noqa: E402
from camera import invert_transform, make_transform                               # noqa: E402

# SET_POSITION_TARGET_LOCAL_NED type_mask (a SET bit means IGNORE that field).
# Position + velocity + acceleration feed-forward + yaw; bit 512 (force) is
# left clear so afx/afy/afz are accelerations.
TYPE_MASK_POS_VEL_ACC_YAW = IGN_YAW_RATE                                         # = 2048
TYPE_MASK_HOLD = IGN_VX | IGN_VY | IGN_VZ | IGN_AX | IGN_AY | IGN_AZ | IGN_YAW_RATE   # = 2552
MAV_AUTOPILOT_PX4 = 12
MAV_COMP_ID_AUTOPILOT1 = 1

DEFAULT_MANIFEST = "/workspace/test_gates.json"
LOG_FIELDS = ["phase", "t",
              "sp_x", "sp_y", "sp_z", "sp_vx", "sp_vy", "sp_vz", "sp_yaw_deg",
              "x", "y", "z", "vx", "vy", "vz", "yaw_deg", "main_mode"]


# --------------------------------------------------------------------------
# Pure geometry / planning (no pymavlink)
# --------------------------------------------------------------------------

def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_enu_to_ned(yaw_enu: float) -> float:
    """ENU yaw (rad CCW from east) -> PX4 yaw (rad CW from north)."""
    return wrap_pi(math.pi / 2.0 - yaw_enu)


def yaw_ned_to_enu(yaw_ned: float) -> float:
    """PX4 yaw (rad CW from north) -> ENU yaw (rad CCW from east). Same formula: it is an involution."""
    return wrap_pi(math.pi / 2.0 - yaw_ned)


def spawn_body_pose(manifest_raw: dict):
    """
    (position ENU, heading ENU rad) of the drone body when the gates were
    spawned, recovered from the manifest's camera_pose_usd through the static
    camera mount (the inverse of what spawn_test_gates.py / simulate_min_snap
    do going body -> camera). Raises ValueError if the manifest lacks the
    camera pose.
    """
    cam = manifest_raw.get("camera_pose_usd") if isinstance(manifest_raw, dict) else None
    if not cam or "position" not in cam or "R_world_cam_usd" not in cam:
        raise ValueError("manifest has no camera_pose_usd position + R_world_cam_usd "
                         "(re-run spawn_test_gates.py)")
    T_world_cam = make_transform(np.asarray(cam["R_world_cam_usd"], dtype=float).reshape(3, 3),
                                 np.asarray(cam["position"], dtype=float))
    T_world_body = T_world_cam @ invert_transform(T_body_cam_usd_from_mount())
    R = T_world_body[:3, :3]
    return T_world_body[:3, 3].copy(), math.atan2(R[1, 0], R[0, 0])


def _segment_distance(p0, p1, q0, q1, n: int = 200) -> float:
    """Min distance between segments p0-p1 and q0-q1 (dense sampling; plenty
    for a clearance check at metre scale)."""
    s = np.linspace(0.0, 1.0, n)[:, None]
    P = p0 + s * (p1 - p0)
    Q = q0 + s * (q1 - q0)
    return float(np.min(np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)))


def path_frame_clearance(a_enu, b_enu, gates):
    """Per gate: closest approach (m) of the straight path a->b to any of the
    gate's four frame bars. Passing through an opening is fine; a bar is not."""
    a = np.asarray(a_enu, dtype=float)
    b = np.asarray(b_enu, dtype=float)
    out = []
    for g in gates:
        c = g.corners()
        d = min(_segment_distance(a, b, c[i], c[(i + 1) % 4]) for i in range(4))
        out.append((g.name, d))
    return out


def straight_move(a_enu, b_enu, yaw_a: float, yaw_b: float, speed: float, t: float) -> dict:
    """
    Straight-line move a->b at constant `speed` (sim units), yaw turning the
    short way from yaw_a to yaw_b in step with the distance covered. Past the
    end it holds b with zero velocity.
    """
    a = np.asarray(a_enu, dtype=float)
    b = np.asarray(b_enu, dtype=float)
    dist = float(np.linalg.norm(b - a))
    duration = dist / speed if speed > 0 else 0.0
    frac = 1.0 if duration <= 0 else float(np.clip(t / duration, 0.0, 1.0))
    done = frac >= 1.0
    vel = np.zeros(3) if done or dist == 0 else speed * (b - a) / dist
    yaw = wrap_pi(yaw_a + frac * wrap_pi(yaw_b - yaw_a))
    return {"pos": a + frac * (b - a), "vel": vel, "yaw": yaw, "done": done, "duration": duration}


def gate_ahead(start_enu, heading_enu: float, dist: float, dz: float = 0.0, side: float = 0.8636,
               name: str = "gate_0") -> dict:
    """One manifest gate spec `dist` m straight ahead of start_enu along heading_enu (ENU, rad),
    `dz` m above it, facing along the heading (manifest yaw_deg 0 = flight direction world +X)."""
    p = np.asarray(start_enu, dtype=float)
    return {"name": name, "x": float(p[0] + dist * math.cos(heading_enu)),
            "y": float(p[1] + dist * math.sin(heading_enu)), "z": float(p[2] + dz),
            "yaw_deg": math.degrees(heading_enu), "side": float(side)}


# hires_front lens ahead of the body origin (PX4's position): imu_apps 0.0303 m ahead of body,
# hires_front 0.0408 m ahead of imu_apps (/etc/modalai/extrinsics.conf, Starling 2 Max C29).
CAMERA_AHEAD_OF_BODY_M = 0.071


def fetch_camera_gate(url: str, timeout: float = 3.0):
    """Newest gate detections from live_gate_test.py --serve-port (/latest.json): a list of dicts
    with src, range_m and x_m, y_m, z_m in the OpenCV camera frame (x right, y down, z forward)."""
    import urllib.request
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data


GATE_FROM_CAMERA_LIMITS = {"fwd_min": 1.0, "fwd_max": 4.0, "side": 1.0, "up": 1.0, "angle_deg": 30.0,
                           "min_frames": 5, "max_spread": 0.10}


def expected_in_camera(spec, start_enu, heading_enu: float):
    """Where a gate spec (ENU) should appear in the camera (x right, y down, z forward) for a level drone at
    start_enu facing heading_enu. Inverse of gate_from_camera's placement."""
    p = np.asarray(start_enu, dtype=float)
    dx, dy = spec["x"] - p[0], spec["y"] - p[1]
    c, s = math.cos(heading_enu), math.sin(heading_enu)
    fwd, left = dx * c + dy * s, -dx * s + dy * c
    return np.array([-left, -(spec["z"] - p[2]), fwd - CAMERA_AHEAD_OF_BODY_M])


def gate_from_camera(samples, start_enu, heading_enu: float, side: float = 0.8636, name: str = "gate_0",
                     max_age_s: float = 2.0, limits=None, expect=None, assoc_radius: float = 1.5):
    """One manifest gate spec placed where the camera measures the gate, from several /latest.json
    samples (live_gate_test.py --serve-port). Uses corner fixes (yolo+color) only, one per camera frame,
    and needs >= min_frames of them agreeing within max_spread m (median). Camera frame: x right, y down,
    z forward; the gate normal (nx, ny, nz, its +Z axis) gives its facing. Assumes the drone hovers level
    (a 2 deg tilt moves a gate 2 m away by ~7 cm).

    Refuses (None, reason) if the gate is closer than fwd_min or farther than fwd_max ahead, more than
    `side` m to either side, more than `up` m above or below, or turned more than angle_deg from the
    drone's heading. Returns (spec, message).

    WHICH GATE (2026-11-30 sim rehearsal): with more than one gate in view, each frame uses the fix nearest
    `expect` (the gate's expected camera-frame position, see expected_in_camera) and ignores fixes more than
    assoc_radius m from it; without `expect`, the NEAREST gate (smallest z). Before, the lowest-reprojection
    fix won, so frames mixed gate_0 and gate_1 and the anchor refused (fixes 2.71 m apart)."""
    lim = dict(GATE_FROM_CAMERA_LIMITS, **(limits or {}))
    per_frame = {}
    for data in samples:
        if data is None or data.get("age_s") is None or data["age_s"] > max_age_s:
            continue
        dets = [d for d in data.get("detections", []) if d.get("src") == "yolo+color" and d.get("z_m") is not None]
        if expect is not None:
            e = np.asarray(expect, dtype=float)
            dist = {id(d): float(np.linalg.norm(np.array([d["x_m"], d["y_m"], d["z_m"]]) - e)) for d in dets}
            dets = [d for d in dets if dist[id(d)] <= assoc_radius]
            key = (lambda d: dist[id(d)])
        else:
            key = (lambda d: d["z_m"])
        if dets:
            per_frame[data.get("frame")] = min(dets, key=key)
    dets = list(per_frame.values())
    if len(dets) < lim["min_frames"]:
        return None, (f"only {len(dets)} camera frames with a corner fix of the gate"
                      + (f" within {assoc_radius} m of where the tape puts it" if expect is not None else "")
                      + f" (need {lim['min_frames']}): is the whole gate in view and live_gate_test.py running?")
    P = np.array([[d["x_m"], d["y_m"], d["z_m"]] for d in dets])
    med = np.median(P, axis=0)
    spread = float(np.max(np.abs(P - med)))
    if spread > lim["max_spread"]:
        return None, f"the camera's gate fixes disagree by up to {spread:.2f} m (> {lim['max_spread']} m): hold still"
    fwd, right, up = float(med[2]) + CAMERA_AHEAD_OF_BODY_M, float(med[0]), -float(med[1])
    have_n = all(k in d for d in dets for k in ("nx", "nz"))
    if have_n:
        nx = float(np.median([d["nx"] for d in dets]))
        nz = float(np.median([d["nz"] for d in dets]))
        if nz < 0:                                    # normal toward the camera: flip to the flight direction
            nx, nz = -nx, -nz
        angle = math.atan2(-nx, nz)                   # + = gate turned to the left (CCW, ENU) of the heading
    else:
        angle = 0.0
    msg = (f"camera places the gate {fwd:.2f} m ahead, {right:+.2f} m right, {up:+.2f} m up, turned "
           f"{math.degrees(angle):+.1f} deg from the heading ({len(dets)} frames, spread {spread:.2f} m)"
           + ("" if have_n else "; no gate normal in /latest.json (old live_gate_test.py): assumed square"))
    bad = []
    if not lim["fwd_min"] <= fwd <= lim["fwd_max"]:
        bad.append(f"{fwd:.2f} m ahead (allowed {lim['fwd_min']}-{lim['fwd_max']} m)")
    if abs(right) > lim["side"]:
        bad.append(f"{right:+.2f} m to the side (allowed +/-{lim['side']} m)")
    if abs(up) > lim["up"]:
        bad.append(f"{up:+.2f} m up (allowed +/-{lim['up']} m)")
    if abs(math.degrees(angle)) > lim["angle_deg"]:
        bad.append(f"turned {math.degrees(angle):+.1f} deg (allowed +/-{lim['angle_deg']:.0f} deg)")
    if bad:
        return None, msg + ". Outside the limits: " + "; ".join(bad)
    p = np.asarray(start_enu, dtype=float)
    h = heading_enu
    spec = {"name": name,
            "x": float(p[0] + fwd * math.cos(h) + right * math.sin(h)),
            "y": float(p[1] + fwd * math.sin(h) - right * math.cos(h)),
            "z": float(p[2] + up), "yaw_deg": math.degrees(h + angle), "side": float(side)}
    return spec, msg


def load_relative_course(path):
    """A taped course (see px4/courses/README.md): gates measured from the start spot and heading.
    Returns (name, [gate dicts]); each gate has ahead (m), left (m), height (m above the floor) or
    up (m above the start hover), and optionally yaw_deg (vs the start heading, + = turned left / CCW)
    and side (opening, m)."""
    with open(path) as f:
        raw = json.load(f)
    gates = raw["gates"]
    if not gates:
        raise ValueError(f"{path}: no gates")
    for i, g in enumerate(gates):
        if "ahead" not in g or "left" not in g or ("height" not in g and "up" not in g):
            raise ValueError(f"{path}: gate {i} needs ahead, left, and height (or up)")
    return raw.get("course_name", os.path.splitext(os.path.basename(path))[0]), gates


def relative_course_specs(gates_rel, start_enu, heading_enu: float, floor_z=None, default_side: float = 0.8636):
    """Manifest gate specs (ENU, PX4's frame) for a taped course, from the drone's start position and
    heading. `height` is above the floor (floor_z = PX4's z of the floor, e.g. start z - rangefinder);
    `up` is above the start position."""
    p = np.asarray(start_enu, dtype=float)
    c, s = math.cos(heading_enu), math.sin(heading_enu)
    specs = []
    for i, g in enumerate(gates_rel):
        a, l = float(g["ahead"]), float(g["left"])
        if "height" in g:
            if floor_z is None:
                raise ValueError(f"gate {i} gives a height above the floor, but the floor height is unknown "
                                 f"(no rangefinder reading)")
            z = float(floor_z) + float(g["height"])
        else:
            z = p[2] + float(g["up"])
        specs.append({"name": g.get("name", f"gate_{i}"), "x": float(p[0] + a * c - l * s),
                      "y": float(p[1] + a * s + l * c), "z": z,
                      "yaw_deg": math.degrees(heading_enu) + float(g.get("yaw_deg", 0.0)),
                      "side": float(g.get("side", default_side))})
    return specs


ANCHOR_LIMITS = {"fwd_min": 1.0, "fwd_max": 6.0, "side": 2.5, "up": 2.0, "angle_deg": 45.0}


def anchor_course(specs, measured0, max_xy: float = 0.5, max_z: float = 0.3, max_yaw_deg: float = 15.0):
    """Shift a taped course so its first gate sits where the camera measured it (measured0: a spec from
    gate_from_camera). Translation only: one gate can't separate a heading error from a position error,
    so the measured gate's facing is only checked, not applied. Returns (specs, shift, message) or
    (None, shift, reason) when the camera disagrees with the tape by more than the limits."""
    d = np.array([measured0["x"] - specs[0]["x"], measured0["y"] - specs[0]["y"], measured0["z"] - specs[0]["z"]])
    dyaw = (measured0["yaw_deg"] - specs[0]["yaw_deg"] + 180.0) % 360.0 - 180.0
    msg = (f"camera moves {specs[0]['name']} by {d[0]:+.2f} E / {d[1]:+.2f} N / {d[2]:+.2f} up m "
           f"({float(np.hypot(d[0], d[1])):.2f} m horizontally) and sees it turned {dyaw:+.1f} deg from the tape")
    bad = []
    if float(np.hypot(d[0], d[1])) > max_xy:
        bad.append(f"horizontal shift > {max_xy} m")
    if abs(d[2]) > max_z:
        bad.append(f"height shift > {max_z} m")
    if abs(dyaw) > max_yaw_deg:
        bad.append(f"facing differs by > {max_yaw_deg:.0f} deg")
    if bad:
        return None, d, msg + ". Too far from the taped course: " + "; ".join(bad)
    out = [dict(g, x=g["x"] + d[0], y=g["y"] + d[1], z=g["z"] + d[2]) for g in specs]
    return out, d, msg


def sample_camera(url, sleep, n: int = 15, dt: float = 0.1):
    """n /latest.json samples, dt apart. Raises on any fetch / parse failure."""
    out = []
    for _ in range(n):
        out.append(fetch_camera_gate(url))
        sleep(dt)
    return out


def camera_check(data, dist: float, dz: float, tol: float, max_age_s: float = 2.0):
    """Compare the camera's newest gate estimate with the gate `dist` m ahead, `dz` m up.
    Returns (ok, message). Uses corner fixes (yolo+color) only: box-only fixes assume a facing
    gate and give no angle. Expected in the camera: x ~ 0, y ~ -dz (y is down), z ~ dist - lens offset.
    The age comes from the server (age_s, the drone's own clock): the laptop's clock may differ."""
    age = data.get("age_s")
    if age is None or age > max_age_s:
        return False, ("camera has no frame yet" if age is None else
                       f"camera data is {age:.1f} s old (is live_gate_test.py still running?)")
    dets = [d for d in data.get("detections", []) if d.get("src") == "yolo+color" and d.get("z_m") is not None]
    if not dets:
        return False, "the camera has no corner fix of a gate in its newest frame"
    d = min(dets, key=lambda g: abs(g["z_m"] - dist))
    exp = np.array([0.0, -dz, dist - CAMERA_AHEAD_OF_BODY_M])
    got = np.array([d["x_m"], d["y_m"], d["z_m"]])
    err = got - exp
    msg = (f"camera sees the gate at x {got[0]:+.2f} (right), y {got[1]:+.2f} (down), z {got[2]:.2f} m "
           f"(forward); expected {exp[0]:+.2f}, {exp[1]:+.2f}, {exp[2]:.2f}; difference "
           f"{err[0]:+.2f} / {err[1]:+.2f} / {err[2]:+.2f} m (tolerance {tol} m)")
    return bool(np.all(np.abs(err) <= tol)), msg


def plan_course(gates, start_enu, heading_enu: float, v_max: float, a_max: float, verbose: bool = False,
                yaw_mode: str = "velocity", standoff: float = 1.0, finish_dist: float = 4.0):
    """Min-snap plan from start_enu through gates (ENU). Returns (traj, waypoints, ref).
    yaw_mode "next_gate" looks at the next gate (Trajectory/min_snap_planner.look_at_yaw_profile),
    which keeps the gates in the camera for the VIO. standoff: the pre/post points' distance from
    each gate; finish_dist: where the plan stops past the last gate."""
    traj, wps = plan_gate_trajectory(gates, np.asarray(start_enu, dtype=float),
                                     v_max=v_max, a_max=a_max, verbose=verbose,
                                     standoff=standoff, finish_dist=finish_dist)
    if yaw_mode == "next_gate":
        from min_snap_planner import look_at_yaw_profile
        return traj, wps, TrajectoryReference(traj, start_yaw=heading_enu,
                                              yaw_profile=look_at_yaw_profile(traj, wps, gates, heading_enu))
    if yaw_mode != "velocity":
        raise ValueError(f"unknown yaw_mode {yaw_mode!r} (use 'velocity' or 'next_gate')")
    return traj, wps, TrajectoryReference(traj, start_yaw=heading_enu)


def plan_peaks(traj):
    _, _, vel, acc, _, _ = traj.sample(0.005)
    return float(np.linalg.norm(vel, axis=1).max()), float(np.linalg.norm(acc, axis=1).max())


class Setpoints:
    """Time-indexed setpoints from a planned trajectory. Past the end it holds
    the final position with zero velocity / acceleration."""

    def __init__(self, traj, ref):
        self.traj = traj
        self.ref = ref
        self.duration = float(traj.duration)

    def at(self, t: float) -> dict:
        tc = float(np.clip(t, 0.0, self.duration))
        pos = self.traj.evaluate(tc, 0)
        if t >= self.duration:
            vel = np.zeros(3)
            acc = np.zeros(3)
        else:
            vel = self.traj.evaluate(tc, 1)
            acc = self.traj.evaluate(tc, 2)
        yaw_enu = float(np.interp(tc, self.ref.times, self.ref.states[5]))
        return {"t": float(t), "pos_enu": pos, "vel_enu": vel, "acc_enu": acc, "yaw_enu": yaw_enu,
                "pos_ned": enu_to_ned(pos), "vel_ned": enu_to_ned(vel), "acc_ned": enu_to_ned(acc),
                "yaw_ned": yaw_enu_to_ned(yaw_enu)}


class ReplanFollower:
    """Setpoints for OffboardRun from course_replan.CourseReplanner while it keeps replanning (--replan).

    Trajectory time tau = time_scale x (wall seconds since the trajectory phase started); the first plan
    starts at tau = 0. The control loop (setpoint(), 50 Hz) logs the drone's pose and returns the current
    plan's setpoint at tau. The slow part runs in a BACKGROUND THREAD (threaded=True, the default): every
    cam_period_s it reads the camera's newest gate fixes and fuses them with the pose at the image time
    (now - age_s), and it runs the replanner, which takes 0.1-0.5 s per replan on a laptop and more on the
    VOXL 2. The control loop never waits for it. PLANNING AHEAD: each replan starts from where the current
    plan will be lead_s later (tau + lead), and the control loop keeps flying the current plan until the new
    one's start time, where the two agree exactly, so a swap never jumps the setpoint even though the
    replan took time. lead_s adapts to 1.5x the slowest recent replan (0.4-2.5 s of trajectory time); a
    replan slower than its lead is still used (its start is then in the past, a small jump).
    threaded=False (--replan-sync) does the same work inside the control loop: deterministic, for tests
    and simulators with a fake clock."""

    def __init__(self, course, link, camera_url=None, time_scale=1.0, cam_period_s=0.1, clock=time.monotonic,
                 threaded=True, sleep=time.sleep):
        import threading
        from course_replan import PoseHistory
        self.course, self.v, self.url = course, link, camera_url
        self.time_scale, self.cam_period, self.clock = time_scale, cam_period_s, clock
        self.threaded, self._sleep = threaded, sleep
        self.lead = 0.6 if threaded else 0.0          # trajectory seconds ahead each replan starts
        self.n_late = 0                               # replans that finished after their start time
        self.hist = PoseHistory()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._est = None
        self.t_eng = None
        self.t_cam = -1e9
        self.plan = None
        self._sp = None
        self.n_cam_reads = self.n_cam_errors = 0
        self.worker_error = None

    def engage(self):
        """The trajectory phase starts now: the prepared (first) plan starts at tau = 0."""
        self.t_eng = self.clock()
        self.plan = self.course.replanner.plans[-1]
        self.plan.t0 = 0.0
        self.course.replanner._last_plan_t = 0.0
        self._sp = Setpoints(self.plan.traj, self.plan.ref)
        if self.threaded:
            import threading
            self._thread = threading.Thread(target=self._work, name="replan", daemon=True)
            self._thread.start()

    def tau(self):
        return self.time_scale * (self.clock() - self.t_eng)

    # -- the slow part (worker thread, or inline with threaded=False)
    def _camera(self, now):
        if not self.url or now - self.t_cam < self.cam_period:
            return
        self.t_cam = now
        try:
            data = fetch_camera_gate(self.url, timeout=0.2)
        except Exception:                     # noqa: BLE001 -- a lost camera read just means no correction
            self.n_cam_errors += 1
            return
        self.n_cam_reads += 1
        age = data.get("age_s") if isinstance(data, dict) else None
        if age is None or age > 1.0:
            return
        t_img = now - float(age)
        with self._lock:
            pose = self.hist.at(t_img)
        self.course.add_fixes(self.time_scale * (t_img - self.t_eng), data, pose)

    def _step_slow(self):
        now = self.clock()
        self._camera(now)
        with self._lock:
            est = None if self._est is None else self._est.copy()
        if est is not None:
            n = len(self.course.replans)
            t_start = self.time_scale * (now - self.t_eng) + self.lead
            self.course.update(t_start, est)
            if self.threaded and len(self.course.replans) > n:
                ms = self.course.replans[-1][2]
                if self.tau() > t_start:
                    self.n_late += 1
                recent = [m for _, _, m in self.course.replans[-5:] if m == m]
                self.lead = min(2.5, max(0.4, 1.5 * self.time_scale * max(recent) / 1000.0))

    def _work(self):
        try:
            while not self._stop.is_set():
                self._step_slow()
                self._sleep(0.02)
        except Exception as e:                # noqa: BLE001 -- keep flying the last plan, report it
            self.worker_error = f"{type(e).__name__}: {e}"

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # -- the control loop
    def setpoint(self, _t_phase):
        now = self.clock()
        if self.v.pos_ned is not None:
            with self._lock:
                self.hist.add(now, self.v.pos_ned, getattr(self.v, "roll", 0.0), getattr(self.v, "pitch", 0.0),
                              self.v.yaw if self.v.yaw is not None else 0.0)
                self._est = ned_to_enu(self.v.pos_ned)
            if not self.threaded:
                self._step_slow()
        plans = self.course.replanner.plans
        tau = self.tau()
        if plans and plans[-1] is not self.plan and tau >= plans[-1].t0:   # switch only at the new plan's start
            self.plan = plans[-1]
            self._sp = Setpoints(self.plan.traj, self.plan.ref)
        return self._sp.at(tau - self.plan.t0)

    def done(self):
        tau = self.tau()
        latest = self.course.replanner.plans[-1]
        return tau >= latest.t0 and (self.course.finished(tau) or tau > latest.end_time() + 2.0)

    def end_setpoint(self):
        self.stop()
        return self._sp.at(self._sp.duration)


def crossing_report(times, pos_enu, vel_enu, gates):
    """(all_passed, lines) for a path against gates, like simulate_min_snap.report_crossings."""
    lines, ok = [], True
    for gate, crossings in gate_crossings(np.asarray(times), np.asarray(pos_enu), np.asarray(vel_enu), gates):
        through = [c for c in crossings if c['inside'] and c['forward']]
        if not through:
            ok = False
            lines.append(f"{gate.name}: MISSED")
        for c in through:
            margin = gate.side / 2 - np.max(np.abs(c['offset']))
            lines.append(f"{gate.name}: t={c['time']:5.2f}s  offset=({c['offset'][0]:+.2f}, "
                         f"{c['offset'][1]:+.2f}) m  frame margin {margin:.2f} m  "
                         f"angle {c['angle_deg']:4.1f} deg  speed {c['speed']:.2f} m/s")
        for c in crossings:
            if not (c['inside'] and c['forward']):
                what = "BACKWARDS through" if c['inside'] else \
                    f"past the frame ({np.max(np.abs(c['offset'])) - gate.side / 2:.2f} m outside)"
                lines.append(f"{gate.name}: t={c['time']:5.2f}s  {what}")
    return ok, lines


def planned_report(traj, gates):
    t, p, v, *_ = traj.sample(0.005)
    return crossing_report(t, p, v, gates)


def tracking_error(meas_enu, sp_enu) -> float:
    return float(np.linalg.norm(np.asarray(meas_enu, dtype=float) - np.asarray(sp_enu, dtype=float)))


def sim_speed_ratio(t_wall, pos_enu, vel_enu, min_path_m: float = 0.3):
    """
    How fast the simulation runs relative to the wall clock: the distance the
    drone actually covered per wall second, divided by the distance its
    reported velocity (sim units) implies. 1.0 = real time. None if the drone
    barely moved (not enough signal).
    """
    t = np.asarray(t_wall, dtype=float)
    p = np.asarray(pos_enu, dtype=float)
    v = np.asarray(vel_enu, dtype=float)
    if len(t) < 3:
        return None
    implied = np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)[:, None], axis=0)
    observed = p[-1] - p[0]
    n = float(np.linalg.norm(implied))
    if n < min_path_m:
        return None
    return float(np.dot(observed, implied) / n ** 2)


def flight_summary(rows, gates):
    """Gate passes, tracking error and sim speed ratio of the logged 'trajectory' phase."""
    traj_rows = [r for r in rows if r["phase"] == "trajectory" and r["x"] is not None]
    if len(traj_rows) < 2:
        return {"gates_passed": False, "crossings": ["no trajectory samples logged"],
                "err_mean_m": None, "err_max_m": None, "samples": len(traj_rows),
                "sim_speed_ratio": None}
    t = np.array([r["t"] for r in traj_rows])
    pos = np.array([[r["x"], r["y"], r["z"]] for r in traj_rows])
    vel = np.array([[r["vx"], r["vy"], r["vz"]] for r in traj_rows])
    sp = np.array([[r["sp_x"], r["sp_y"], r["sp_z"]] for r in traj_rows])
    err = np.linalg.norm(pos - sp, axis=1)
    ok, lines = crossing_report(t, pos, vel, gates)
    return {"gates_passed": bool(ok), "crossings": lines, "err_mean_m": float(err.mean()),
            "err_max_m": float(err.max()), "samples": len(traj_rows),
            "sim_speed_ratio": sim_speed_ratio(t, pos, vel)}


def write_plan_csv(path, setpoints: Setpoints, dt: float = 0.02):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az", "yaw_enu_deg"])
        for t in np.arange(0.0, setpoints.duration + 1e-9, dt):
            s = setpoints.at(t)
            w.writerow([f"{t:.3f}"] + [f"{v:.5f}" for v in (*s["pos_enu"], *s["vel_enu"], *s["acc_enu"])]
                       + [f"{math.degrees(s['yaw_enu']):.3f}"])


def write_log_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else
                            (f"{r[k]:.5f}" if isinstance(r[k], float) else r[k])) for k in LOG_FIELDS})


# --------------------------------------------------------------------------
# MAVLink (pymavlink master passed in; UNTESTED against the cluster)
# --------------------------------------------------------------------------

def _param_name(pid):
    return (pid.decode(errors="replace") if isinstance(pid, bytes) else str(pid)).split("\x00")[0]


def _param_decode(value, ptype):
    """PX4 sends integer parameters as their int32 bits inside PARAM_VALUE's float (MAVLink "bytewise"
    encoding): EKF2_HGT_REF = 2 arrives as 2.8e-45. Types 1-6 are the (u)int8/16/32 ones; 9/10 are float."""
    import struct
    if ptype in (1, 2, 3, 4, 5, 6):
        return struct.unpack("<i", struct.pack("<f", float(value)))[0]
    return float(value)


class PX4Link(Vehicle):
    """fly_gate_approach.Vehicle plus measured velocity, a receive timestamp
    and full pos/vel/acc/yaw setpoints."""

    def __init__(self, master, clock=time.monotonic):
        super().__init__(master)
        self.vel_ned = None
        self.last_pos_time = None
        self.sub_mode = None
        self.roll = self.pitch = 0.0      # from ATTITUDE (the --replan camera geometry needs the tilt)
        self.clock = clock
        self.last = {}        # newest message of every type from the autopilot: {type: (receive time, msg)}
        self.params = {}      # PARAM_VALUE replies, decoded (preflight.py reads these)

    def poll(self):
        while True:
            msg = self.m.recv_match(blocking=False)
            if msg is None:
                return
            t = msg.get_type()
            if msg.get_srcSystem() == self.m.target_system:
                self.last[t] = (self.clock(), msg)
            if t == "PARAM_VALUE":
                self.params[_param_name(msg.param_id)] = _param_decode(msg.param_value, msg.param_type)
            if t == "LOCAL_POSITION_NED":
                self.pos_ned = np.array([msg.x, msg.y, msg.z], dtype=float)
                self.vel_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=float)
                self.last_pos_time = self.clock()
            elif t == "ATTITUDE":
                self.yaw = float(msg.yaw)
                self.roll = float(getattr(msg, "roll", 0.0))
                self.pitch = float(getattr(msg, "pitch", 0.0))
            elif (t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system
                  and msg.autopilot == MAV_AUTOPILOT_PX4):
                # Only the flight controller's heartbeat carries the real
                # arm state and mode; other components of system 1 on this
                # link (2026-10-23 dry run: the first heartbeat came from
                # component 0) report their own, which would read as
                # "PX4 left OFFBOARD".
                self.armed = bool(msg.base_mode & MAV_MODE_FLAG_SAFETY_ARMED)
                self.main_mode = (msg.custom_mode >> 16) & 0xFF
                self.sub_mode = (msg.custom_mode >> 24) & 0xFF

    def send_full(self, pos_ned, vel_ned, acc_ned, yaw_ned, type_mask):
        self.m.mav.set_position_target_local_ned_send(
            0, self.m.target_system, self.m.target_component, MAV_FRAME_LOCAL_NED, type_mask,
            float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2]),
            float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2]),
            float(acc_ned[0]), float(acc_ned[1]), float(acc_ned[2]),
            float(yaw_ned), 0.0)


PX4_SUB_AUTO_LOITER = 3      # Hold: needs a global position, so never available indoors (see HOLD = POSITION MODE)
PX4_SUB_AUTO_LAND = 6
PX4_MAIN_POSCTL = 3
PX4_MAIN_AUTO = 4
MAV_CMD_DO_SET_MODE = 176
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
PX4_MODE_NAMES = {1: "Manual", 2: "Altitude", 3: "Position", 4: "Auto", 5: "Acro", 6: "Offboard", 7: "Stabilized"}
PX4_AUTO_NAMES = {3: "Hold", 6: "Land", 2: "Takeoff", 4: "Mission", 5: "RTL"}


def mode_name(main, sub=None):
    if main == 4:
        return f"Auto.{PX4_AUTO_NAMES.get(sub, sub)}"
    return PX4_MODE_NAMES.get(main, str(main))


def hand_off(link, stream_once, main=PX4_MAIN_POSCTL, sub=0, timeout=3.0, retry_s=0.25,
             rate_hz=50.0, clock=time.monotonic, sleep=time.sleep, out=print, warn=True):
    """Leave OFFBOARD safely: request PX4 mode (main, sub), default Position, and CONFIRM it.

    2026-11-24: the takeoff script sent Hold once and stopped streaming; PX4 never took it, stayed in
    OFFBOARD with no setpoints, and 1 s later its offboard-loss failsafe (COM_OBL_RC_ACT) picked a mode
    instead. So: keep calling stream_once() (a hold setpoint, which keeps OFFBOARD valid) every tick and
    repeat the request every retry_s, until PX4's heartbeat shows it left OFFBOARD:
      - PX4 in the requested mode           -> confirmed
      - PX4 in any other mode               -> someone else changed it (the pilot): stop, send nothing more
      - still OFFBOARD after timeout        -> stop streaming and say so: PX4's offboard-loss failsafe acts
    If PX4 is not in OFFBOARD to begin with (e.g. the pilot already took over), nothing is sent at all.
    Returns (confirmed: bool, message)."""
    link.poll()
    if link.main_mode != PX4_MAIN_OFFBOARD:
        return False, f"PX4 not in OFFBOARD ({mode_name(link.main_mode, link.sub_mode)}): nothing to hand off"
    want = mode_name(main, sub)
    t0 = clock()
    last_req = None
    k = 0
    while clock() - t0 < timeout:
        stream_once()
        link.poll()
        if link.main_mode != PX4_MAIN_OFFBOARD:
            now = mode_name(link.main_mode, link.sub_mode)
            if link.main_mode == main and (main != 4 or link.sub_mode == sub):
                return True, f"PX4 confirmed {now} after {clock() - t0:.2f} s"
            return False, f"PX4 went to {now}, not {want} (the pilot or a failsafe changed it); sending nothing more"
        if last_req is None or clock() - last_req >= retry_s:
            link.command(MAV_CMD_DO_SET_MODE, MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)
            last_req = clock()
        k += 1
        sleep(max(0.0, t0 + k / rate_hz - clock()))
    if warn:
        out(f"WARNING: PX4 did not leave OFFBOARD for {want} within {timeout:.1f} s; stopping setpoints, so PX4's "
            f"offboard-loss failsafe (COM_OF_LOSS_T / COM_OBL_RC_ACT) takes over. Pilot: take control.")
    return False, f"PX4 did not confirm {want} within {timeout:.1f} s; left to PX4's offboard-loss failsafe"


def hand_off_hover_or_land(link, stream_once, land=False, rate_hz=50.0, clock=time.monotonic,
                           sleep=time.sleep, out=print):
    """land=True: hand_off to AUTO.LAND. Otherwise to Position mode (hover where it is, see HOLD = POSITION
    MODE); if PX4 won't take Position within 2 s while still in OFFBOARD (e.g. no RC link), ask for Land."""
    kw = dict(rate_hz=rate_hz, clock=clock, sleep=sleep, out=out)
    if land:
        return hand_off(link, stream_once, main=PX4_MAIN_AUTO, sub=PX4_SUB_AUTO_LAND, **kw)
    ok, msg = hand_off(link, stream_once, main=PX4_MAIN_POSCTL, sub=0, timeout=2.0, warn=False, **kw)
    if ok or link.main_mode != PX4_MAIN_OFFBOARD:
        return ok, msg
    out("Position mode not accepted (no RC link?): asking PX4 to LAND instead")
    ok2, msg2 = hand_off(link, stream_once, main=PX4_MAIN_AUTO, sub=PX4_SUB_AUTO_LAND, timeout=2.0, **kw)
    return ok2, f"Position not accepted; {msg2}"


class OffboardRun:
    """
    The OFFBOARD sequence. clock/sleep are injectable so the tests can fly it
    against a fake PX4 in simulated time.
    """

    def __init__(self, link: PX4Link, setpoints: Setpoints, rate_hz=50.0, hover_s=3.0,
                 max_error=1.5, stale_s=0.5, time_scale=1.0, reposition_speed=None,
                 settle_tol=0.15, settle_timeout=20.0, baro=True, max_accel=None, end="land", replan=None,
                 clock=time.monotonic, sleep=time.sleep, out=print):
        self.replan = replan            # ReplanFollower (--replan) or None (fly self.sp as planned)
        self.end = end                  # after a COMPLETED run: "land" (AUTO.LAND) or "hold" (AUTO.LOITER)
        import baro_check
        import accel_check
        self.accel_check = accel_check
        self.accel = accel_check.VelocityJumpCheck(accel_check.DEFAULT_MARGIN if max_accel is None else max_accel)
        self.land = False               # set when the velocity failsafe fires: hand off to LAND, not Hold
        self.baro_check = baro_check
        self.baro = baro_check.BaroCrossCheck() if baro else None
        self.v = link
        self.sp = setpoints
        self.time_scale = time_scale    # trajectory seconds per wall second (sim speed)
        # Not None -> fly straight to the trajectory start (sp.at(0)) at this
        # speed (sim units) before the hover, instead of assuming the drone is there.
        self.reposition_speed = reposition_speed
        self.settle_tol = settle_tol
        self.settle_timeout = settle_timeout
        self.dt = 1.0 / rate_hz
        self.hover_s = hover_s
        self.max_error = max_error
        self.stale_s = stale_s
        self.clock = clock
        self.sleep = sleep
        self.out = out
        self.rows = []
        self.status = "not started"

    # -- helpers ---------------------------------------------------------
    def _measured(self):
        if self.v.pos_ned is None:
            return None, None, None
        vel = self.v.vel_ned if self.v.vel_ned is not None else np.zeros(3)
        yaw = yaw_ned_to_enu(self.v.yaw) if self.v.yaw is not None else None
        return ned_to_enu(self.v.pos_ned), ned_to_enu(vel), yaw

    def _log(self, phase, t, sp_pos_enu, sp_vel_enu, sp_yaw_enu):
        pos, vel, yaw = self._measured()
        self.rows.append({
            "phase": phase, "t": float(t),
            "sp_x": float(sp_pos_enu[0]), "sp_y": float(sp_pos_enu[1]), "sp_z": float(sp_pos_enu[2]),
            "sp_vx": float(sp_vel_enu[0]), "sp_vy": float(sp_vel_enu[1]), "sp_vz": float(sp_vel_enu[2]),
            "sp_yaw_deg": math.degrees(sp_yaw_enu),
            "x": None if pos is None else float(pos[0]), "y": None if pos is None else float(pos[1]),
            "z": None if pos is None else float(pos[2]),
            "vx": None if vel is None else float(vel[0]), "vy": None if vel is None else float(vel[1]),
            "vz": None if vel is None else float(vel[2]),
            "yaw_deg": None if yaw is None else math.degrees(yaw),
            "main_mode": self.v.main_mode})

    def _stream(self, phase, seconds, fn, until=None, check=None):
        """Send fn(t) -> (pos_enu, vel_enu, acc_enu, yaw_enu, mask) every tick on
        a fixed schedule for `seconds`, or until until() is true. check(t) may
        return an abort reason. Returns (elapsed, abort_reason or None)."""
        t0 = self.clock()
        k = 0
        while True:
            t = self.clock() - t0
            if t >= seconds or (until is not None and until()):
                return t, None
            pos, vel, acc, yaw, mask = fn(t)
            self.v.send_full(enu_to_ned(pos), enu_to_ned(vel), enu_to_ned(acc), yaw_enu_to_ned(yaw), mask)
            self.v.poll()
            self._log(phase, t, pos, vel, yaw)
            if check is not None:
                reason = check(t, pos)
                if reason:
                    return t, reason
            k += 1
            self.sleep(max(0.0, t0 + k * self.dt - self.clock()))

    def _hold(self, pos_enu, yaw_enu):
        zero = np.zeros(3)
        return lambda t: (pos_enu, zero, zero, yaw_enu, TYPE_MASK_HOLD)

    # -- sequence --------------------------------------------------------
    def enter_offboard(self, hold_pos_enu, hold_yaw_enu, attempts=5) -> bool:
        hold = self._hold(hold_pos_enu, hold_yaw_enu)
        if self.baro is not None:
            self.baro_check.request_baro(self.v)
        self.out(f"streaming hover setpoints at ENU {np.round(hold_pos_enu, 2)} ...")
        self._stream("pre_offboard", 1.5, hold)
        for _ in range(attempts):
            self.v.set_offboard()
            self._stream("pre_offboard", 0.5, hold, until=lambda: self.v.main_mode == PX4_MAIN_OFFBOARD)
            if self.v.main_mode == PX4_MAIN_OFFBOARD:
                if self.baro is not None:
                    self.baro.reset()                    # baseline: the moment OFFBOARD starts
                self.accel.reset()
                return True
        return False

    def _accel_reason(self):
        """Velocity-jump failsafe (accel_check.py): when it fires, the hand-off goes to LAND."""
        reason = self.accel.update(self.clock(), self.v.vel_ned, self.v.last_pos_time)
        if reason:
            self.land = True
            self.out(self.accel_check.PILOT_ALARM)
        return reason

    def _baro_reason(self):
        """In-flight height-vs-barometer cross-check (baro_check.py); prints the pilot alarm when it fires.
        Runs the velocity-jump failsafe first."""
        reason = self._accel_reason()
        if reason:
            return reason
        if self.baro is None or self.v.pos_ned is None:
            return None
        alt, t_alt = self.baro_check.baro_from_link(self.v)
        reason = self.baro.update(self.clock(), self.v.pos_ned[2], alt, t_alt)
        if reason:
            self.out(self.baro_check.PILOT_ALARM)
        return reason

    def _offboard_and_baro_check(self, what):
        return lambda t, p: (f"PX4 left OFFBOARD {what}" if self.v.main_mode != PX4_MAIN_OFFBOARD
                             else self._baro_reason())

    def _trajectory_check(self, t, sp_pos_enu):
        if self.v.main_mode != PX4_MAIN_OFFBOARD:
            return f"PX4 left OFFBOARD (main mode {self.v.main_mode})"
        if self.v.last_pos_time is None or self.clock() - self.v.last_pos_time > self.stale_s:
            return f"no LOCAL_POSITION_NED for more than {self.stale_s} s"
        reason = self._accel_reason()          # before the tracking check: violent motion always LANDs
        if reason:
            return reason
        pos, _, _ = self._measured()
        err = tracking_error(pos, sp_pos_enu)
        if err > self.max_error:
            if self.accel.violent:                 # thrown off course: LAND, as for the velocity failsafe
                self.land = True
                self.out(self.accel_check.PILOT_ALARM)
                return (f"tracking error {err:.2f} m > --max-error {self.max_error} m at t={t:.2f}s while the "
                        f"velocity changes at {self.accel.accel:.1f} m/s^2")
            return f"tracking error {err:.2f} m > --max-error {self.max_error} m at t={t:.2f}s"
        return self._baro_reason()

    def reposition(self, from_pos_enu, from_yaw_enu):
        """Straight line from the current pose to the trajectory start, then
        wait until settled there. Returns an abort reason or None."""
        start = self.sp.at(0.0)
        move = straight_move(from_pos_enu, start["pos_enu"], from_yaw_enu, start["yaw_enu"],
                             self.reposition_speed, 0.0)
        wall_s = move["duration"] / self.time_scale
        self.out(f"repositioning {np.linalg.norm(start['pos_enu'] - from_pos_enu):.2f} m to the start "
                 f"ENU {np.round(start['pos_enu'], 2)} at {self.reposition_speed} m/s "
                 f"(~{wall_s:.0f} s wall) ...")
        zero = np.zeros(3)

        def go(t):
            m = straight_move(from_pos_enu, start["pos_enu"], from_yaw_enu, start["yaw_enu"],
                              self.reposition_speed, self.time_scale * t)
            return m["pos"], m["vel"], zero, m["yaw"], TYPE_MASK_POS_VEL_YAW

        _, reason = self._stream("reposition", wall_s, go, check=self._trajectory_check)
        if reason:
            return f"{reason} (while repositioning)"

        def settled():
            pos, vel, _ = self._measured()
            return (pos is not None and tracking_error(pos, start["pos_enu"]) < self.settle_tol
                    and float(np.linalg.norm(vel)) < 0.2)

        t, reason = self._stream("settle", self.settle_timeout,
                                 self._hold(start["pos_enu"], start["yaw_enu"]), until=settled,
                                 check=self._offboard_and_baro_check("while settling"))
        if reason:
            return reason
        if not settled():
            pos, _, _ = self._measured()
            return (f"did not settle within {self.settle_tol} m of the start in {self.settle_timeout:.0f} s "
                    f"(still {tracking_error(pos, start['pos_enu']):.2f} m away)")
        self.out(f"at the start after {t:.1f} s settling")
        return None

    def execute(self) -> str:
        try:
            start = self.sp.at(0.0)
            if self.reposition_speed is not None:
                # Hold where the drone IS while switching to OFFBOARD: holding
                # the (distant) start would make PX4 jump straight at it.
                self.v.poll()
                here, _, here_yaw = self._measured()
                hold_pos, hold_yaw = here, (here_yaw if here_yaw is not None else start["yaw_enu"])
            else:
                hold_pos, hold_yaw = start["pos_enu"], start["yaw_enu"]
            if not self.enter_offboard(hold_pos, hold_yaw):
                self.status = "aborted: PX4 did not enter OFFBOARD"
                return self.status
            if self.reposition_speed is not None:
                reason = self.reposition(hold_pos, hold_yaw)
                if reason:
                    return self._abort(reason)
            self.out(f"OFFBOARD. hovering at the start {self.hover_s:.1f} s ...")
            _, reason = self._stream("hover", self.hover_s, self._hold(start["pos_enu"], start["yaw_enu"]),
                                     check=self._offboard_and_baro_check("during the hover"))
            if reason:
                return self._abort(reason)

            wall_s = self.sp.duration / self.time_scale
            self.out(f"flying the min-snap trajectory ({self.sp.duration:.2f} s of trajectory time, "
                     f"time scale {self.time_scale:g} -> {wall_s:.1f} s wall)"
                     + (", replanning from the camera" if self.replan is not None else "") + " ...")

            if self.replan is not None:
                self.replan.engage()

                def follow(t):
                    s = self.replan.setpoint(t)
                    return s["pos_enu"], s["vel_enu"], s["acc_enu"], s["yaw_enu"], TYPE_MASK_POS_VEL_ACC_YAW

                _, reason = self._stream("trajectory", 10.0 * wall_s + 60.0, follow, until=self.replan.done,
                                         check=self._trajectory_check)
            else:
                def follow(t):
                    # Position advances at the sim's pace; vel/acc feed-forward stay in sim units.
                    s = self.sp.at(self.time_scale * t)
                    return s["pos_enu"], s["vel_enu"], s["acc_enu"], s["yaw_enu"], TYPE_MASK_POS_VEL_ACC_YAW

                _, reason = self._stream("trajectory", wall_s, follow, check=self._trajectory_check)
            if reason:
                return self._abort(reason)

            end = self.replan.end_setpoint() if self.replan is not None else self.sp.at(self.sp.duration)
            self.out(f"holding the end point {self.hover_s:.1f} s ...")
            _, reason = self._stream("end_hold", self.hover_s, self._hold(end["pos_enu"], end["yaw_enu"]),
                                     check=self._offboard_and_baro_check("during the end hold"))
            if reason:
                return self._abort(reason)
            self.status = "completed"
            return self.status
        except KeyboardInterrupt:
            self.status = "aborted: Ctrl-C"
            self.out("\nCtrl-C")
            return self.status
        finally:
            if self.replan is not None:
                self.replan.stop()
            self.handoff = self._hand_off()

    def _hand_off(self):
        """Hold the measured position while asking PX4 for the next mode until it confirms: LAND after a
        completed run with --end land (default) or after the velocity failsafe; Position mode (hover) after
        any other abort, or Land if PX4 won't take Position. Nothing is sent if PX4 already left OFFBOARD (the pilot took over). See hand_off()."""
        self.v.poll()
        pos, _, yaw = self._measured()
        if pos is None:
            pos, yaw = self.sp.at(0.0)["pos_enu"], self.sp.at(0.0)["yaw_enu"]
        hold = self._hold(pos, yaw if yaw is not None else 0.0)
        t_start = self.clock()

        def stream_once():
            p, vel, acc, y, mask = hold(0.0)
            self.v.send_full(enu_to_ned(p), enu_to_ned(vel), enu_to_ned(acc), yaw_enu_to_ned(y), mask)
            self._log("handoff", self.clock() - t_start, p, vel, y)

        try:
            land = self.land or (self.status == "completed" and self.end == "land")
            ok, msg = hand_off_hover_or_land(self.v, stream_once, land=land, clock=self.clock, sleep=self.sleep,
                                             out=self.out)
        except KeyboardInterrupt:              # a second Ctrl-C: stop sending; PX4's failsafe acts
            ok, msg = False, "Ctrl-C during the hand-off; left to PX4's offboard-loss failsafe"
        self.out(f"hand-off: {msg}")
        return {"confirmed": ok, "message": msg}

    def _abort(self, reason) -> str:
        self.status = f"aborted: {reason}"
        self.out(f"ABORT: {reason}. Holding the measured position and handing PX4 to "
                 f"{'LAND' if self.land else 'Position mode (hover)'}.")
        return self.status


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def default_out_dir():
    base = "/workspace/px4_runs" if os.path.isdir("/workspace") else os.path.join(REPO, "px4", "runs")
    return os.path.join(base, time.strftime("min_snap_%Y%m%d_%H%M%S"))


def find_autopilot(master, timeout=30.0, clock=time.monotonic, out=print):
    """Wait for a HEARTBEAT from a PX4 AUTOPILOT and address the link to it (master.target_system /
    target_component). Heartbeats from anything else on the link are ignored. Before 2026-12-01 the first
    heartbeat of ANY sender won: in Isaac the flow injector's, so the script ignored PX4's own messages and
    refused ("no rangefinder reading"); on the drone other VOXL services send heartbeats too.
    Returns the autopilot's system id, or None on timeout."""
    deadline = clock() + timeout
    others = set()
    while clock() < deadline:
        msg = master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
        if msg is None:
            continue
        sysid, compid = msg.get_srcSystem(), msg.get_srcComponent()
        if getattr(msg, "autopilot", None) == MAV_AUTOPILOT_PX4:
            master.target_system = sysid
            master.target_component = compid if compid == MAV_COMP_ID_AUTOPILOT1 else MAV_COMP_ID_AUTOPILOT1
            note = f"; ignored heartbeats from {sorted(others)} (not PX4)" if others else ""
            out(f"PX4 autopilot heartbeat: system {sysid} component {compid}{note}")
            if compid != MAV_COMP_ID_AUTOPILOT1:
                out(f"  (addressing commands to the autopilot, component {MAV_COMP_ID_AUTOPILOT1})")
            return sysid
        if (sysid, compid) not in others:
            others.add((sysid, compid))
    out(f"no PX4 autopilot heartbeat within {timeout:.0f} s" +
        (f" (heard only {sorted(others)}, none of them PX4)" if others else ""))
    return None


def connect(connection, clock=time.monotonic):
    from pymavlink import mavutil   # lazy: not needed for planning or the tests
    master = mavutil.mavlink_connection(connection)
    print(f"waiting for the PX4 autopilot's heartbeat on {connection} ...")
    if find_autopilot(master, clock=clock) is None:
        raise RuntimeError(f"no PX4 autopilot heartbeat on {connection}")
    link = PX4Link(master, clock=clock)
    link.request_interval(MSG_ID_LOCAL_POSITION_NED, 50)
    link.request_interval(MSG_ID_ATTITUDE, 50)
    return link


def wait_for_pose(link, timeout=10.0, clock=time.monotonic, sleep=time.sleep):
    """Wait for position, attitude AND an autopilot heartbeat (1 Hz, so the
    arm state / mode are real before anything is reported or decided)."""
    deadline = clock() + timeout
    while (link.pos_ned is None or link.yaw is None or link.main_mode is None) and clock() < deadline:
        link.poll()
        sleep(0.05)
    return link.pos_ned is not None and link.yaw is not None and link.main_mode is not None


def run(args, link=None, clock=time.monotonic, sleep=time.sleep, ask=input) -> int:
    course_rel = None
    if args.replan and not args.course_relative:
        print("REFUSING: --replan needs --course-relative (and --camera-url to correct anything).")
        return 2
    if args.anchor_camera and not (args.course_relative and args.camera_url):
        print("REFUSING: --anchor-camera needs --course-relative and --camera-url.")
        return 2
    if args.course_relative:
        if args.gate_ahead is not None or args.gate_from_camera or args.reposition:
            print("REFUSING: --course-relative places the course from the start pose; no --gate-ahead, "
                  "--gate-from-camera or --reposition with it.")
            return 2
        try:
            course_name, course_rel = load_relative_course(args.course_relative)
        except (OSError, ValueError, KeyError) as e:
            print(f"REFUSING: {e}")
            return 2
        manifest_raw, gates = {}, None
        print(f"[gates] {len(course_rel)} gates of the taped course '{course_name}', placed from the start pose"
              + (", anchored on the first gate by the camera" if args.anchor_camera else ""))
    elif args.gate_from_camera:
        if args.gate_ahead is not None or not args.camera_url or args.plan_only or args.reposition:
            print("REFUSING: --gate-from-camera needs --camera-url and a live drone, and no --gate-ahead, "
                  "--plan-only or --reposition.")
            return 2
        manifest_raw, gates = {}, None
        print(f"[gates] one real gate, placed where the camera sees it (opening {args.gate_side} m)")
    elif args.gate_ahead is None:
        with open(args.gates) as f:
            manifest_raw = json.load(f)
        gates = gates_from_manifest(args.gates)
        print(f"[gates] {len(gates)} true gates from {args.gates}")
    else:
        if args.reposition:
            print("REFUSING: --gate-ahead places the gate relative to the drone; it has no --reposition.")
            return 2
        manifest_raw, gates = {}, None      # built from the start pose below
        print(f"[gates] one real gate {args.gate_ahead:.2f} m straight ahead of the start pose, "
              f"{args.gate_dz:+.2f} m up (opening {args.gate_side} m)")

    # ---- live pose ----
    live_enu = None
    if not args.plan_only:
        link = link or connect(args.connection, clock=clock)
        if not wait_for_pose(link, clock=clock, sleep=sleep):
            print("no LOCAL_POSITION_NED / ATTITUDE / autopilot HEARTBEAT within 10 s; aborting")
            return 1
        live_enu = ned_to_enu(link.pos_ned)
        live_heading = yaw_ned_to_enu(link.yaw)
        print(f"[start] live pose ENU {np.round(live_enu, 3)}, heading {math.degrees(live_heading):+.1f} deg "
              f"(PX4 NED {np.round(link.pos_ned, 3)}, yaw {math.degrees(link.yaw):+.1f} deg), "
              f"armed={link.armed}, main mode {link.main_mode}")
        if not link.armed:
            print("REFUSING: PX4 reports the vehicle is not armed. Hover first, e.g. `commander takeoff`.")
            return 1
        if link.pos_ned[2] > -args.min_alt:
            print(f"REFUSING: not airborne (altitude {-link.pos_ned[2]:.2f} m < {args.min_alt} m). "
                  f"Hover first, e.g. `commander takeoff` at the pxh> prompt.")
            return 1
        if args.skip_preflight:
            print("WARNING: --skip-preflight: PX4's estimate sources and health were NOT checked (simulator only).")
        else:
            import preflight
            ok, results, warnings = preflight.run_checks(link, on_ground=False, window_s=2.0, clock=clock, sleep=sleep)
            preflight.report(ok, results, warnings)
            if not ok:
                print("REFUSING: preflight checks failed (see px4/preflight.py for what each one means).")
                return 1

    # ---- start pose: the spawn hover pose (--reposition), --start, or where the drone is ----
    reposition_m = None
    if args.reposition:
        try:
            start_enu, heading_enu = spawn_body_pose(manifest_raw)
        except ValueError as e:
            print(f"REFUSING --reposition: {e}")
            return 2
        print(f"[reposition] start = spawn hover pose ENU {np.round(start_enu, 3)}, "
              f"heading {math.degrees(heading_enu):+.1f} deg")
        if live_enu is not None:
            reposition_m = float(np.linalg.norm(start_enu - live_enu))
            clearance = path_frame_clearance(live_enu, start_enu, gates)
            print(f"[reposition] straight path {reposition_m:.2f} m from the live pose; "
                  f"closest approach to each gate frame:")
            for name, d in clearance:
                print(f"  {name}: {d:.2f} m")
            worst = min(clearance, key=lambda c: c[1])
            if worst[1] < args.reposition_clearance:
                print(f"REFUSING: the reposition path passes {worst[1]:.2f} m from {worst[0]}'s frame "
                      f"(< --reposition-clearance {args.reposition_clearance} m). Move the drone clear "
                      f"of the gates first.")
                return 2
    elif args.plan_only:
        if args.start is None or args.heading is None:
            print("--plan-only needs --start X Y Z and --heading DEG (ENU), or --reposition")
            return 2
        start_enu = np.array(args.start, dtype=float)
        heading_enu = math.radians(args.heading)
    else:
        start_enu, heading_enu = live_enu, live_heading

    os.makedirs(args.out_dir, exist_ok=True)
    gates_path = args.gates
    if course_rel is not None:
        floor_z = None
        if not args.plan_only:
            item = link.last.get("DISTANCE_SENSOR")
            if item is not None and clock() - item[0] < 1.0:
                floor_z = float(start_enu[2]) - item[1].current_distance / 100.0
                print(f"[course] floor at PX4 z {floor_z:+.2f} m (start {start_enu[2]:+.2f} m, rangefinder "
                      f"{item[1].current_distance / 100.0:.2f} m)")
        else:
            floor_z = 0.0                          # --plan-only: --start z is the height above the floor
        try:
            specs = relative_course_specs(course_rel, start_enu, heading_enu, floor_z, args.gate_side)
        except ValueError as e:
            print(f"REFUSING: {e}")
            return 2
        if args.anchor_camera:
            try:
                samples = sample_camera(args.camera_url, sleep)
            except Exception as e:                # noqa: BLE001 -- any fetch / parse failure refuses
                print(f"[camera] could not read {args.camera_url}: {e}")
                print("REFUSING: no camera data for --anchor-camera.")
                return 2
            m0, msg = gate_from_camera(samples, start_enu, heading_enu, specs[0]["side"], limits=ANCHOR_LIMITS,
                                       expect=expected_in_camera(specs[0], start_enu, heading_enu))
            print(f"[camera] {msg}")
            if m0 is None:
                print("REFUSING: the camera can't measure the first gate. Hover on the start spot facing the "
                      "course, with the whole first gate in view, then try again.")
                return 2
            specs, _, amsg = anchor_course(specs, m0, args.anchor_max_xy, args.anchor_max_z)
            print(f"[anchor] {amsg}")
            if specs is None:
                print("REFUSING: the camera and the taped course disagree. Check the start spot, the drone's "
                      "heading and the tape measurements.")
                return 2
        gates_path = os.path.join(args.out_dir, "test_gates.json")
        with open(gates_path, "w") as f:
            json.dump({"yaw_convention": "yaw_deg=0: gate flight direction (+Z) is world +X (ENU); built by "
                                         "--course-relative from the start pose"
                                         + (" and anchored by the camera" if args.anchor_camera else ""),
                       "course_name": course_name, "gates": specs}, f, indent=2)
        gates = gates_from_manifest(gates_path)
        for g in specs:
            print(f"[gates] {g['name']} at ENU ({g['x']:.2f}, {g['y']:.2f}, {g['z']:.2f}), facing {g['yaw_deg']:+.1f} deg")
    elif args.gate_from_camera:
        samples = []
        for _ in range(15):                       # ~1.5 s of camera frames
            try:
                samples.append(fetch_camera_gate(args.camera_url))
            except Exception as e:                # noqa: BLE001 -- any fetch / parse failure refuses
                print(f"[camera] could not read {args.camera_url}: {e}")
                print("REFUSING: no camera data for --gate-from-camera.")
                return 2
            sleep(0.1)
        spec, msg = gate_from_camera(samples, start_enu, heading_enu, args.gate_side)
        print(f"[camera] {msg}")
        if spec is None:
            print("REFUSING: --gate-from-camera can't place the gate safely. Hover facing the gate, roughly at "
                  "its height, 1.5-3 m in front of it, with the whole gate in view, then try again.")
            return 2
        gates_path = os.path.join(args.out_dir, "test_gates.json")
        with open(gates_path, "w") as f:
            json.dump({"yaw_convention": "yaw_deg=0: gate flight direction (+Z) is world +X (ENU); "
                                         "placed by --gate-from-camera", "gates": [spec]}, f, indent=2)
        gates = gates_from_manifest(gates_path)
        print(f"[gates] gate_0 at ENU ({spec['x']:.2f}, {spec['y']:.2f}, {spec['z']:.2f}), "
              f"facing {spec['yaw_deg']:+.1f} deg")
    elif args.gate_ahead is not None:
        spec = gate_ahead(start_enu, heading_enu, args.gate_ahead, args.gate_dz, args.gate_side)
        gates_path = os.path.join(args.out_dir, "test_gates.json")
        with open(gates_path, "w") as f:
            json.dump({"yaw_convention": "yaw_deg=0: gate flight direction (+Z) is world +X (ENU); "
                                         "built by --gate-ahead from the start pose", "gates": [spec]}, f, indent=2)
        gates = gates_from_manifest(gates_path)
        print(f"[gates] gate_0 at ENU ({spec['x']:.2f}, {spec['y']:.2f}, {spec['z']:.2f}), "
              f"facing {spec['yaw_deg']:+.1f} deg")
        if args.camera_url:
            try:
                ok, msg = camera_check(fetch_camera_gate(args.camera_url), args.gate_ahead, args.gate_dz,
                                       args.camera_tol)
            except Exception as e:      # noqa: BLE001 -- any fetch / parse failure refuses
                ok, msg = False, f"could not read {args.camera_url}: {e}"
            print(f"[camera] {msg}")
            if not ok:
                print("REFUSING: the camera does not confirm the gate where --gate-ahead puts it. Check the "
                      "taped distance, the drone's heading and height, then try again.")
                return 2
        elif not args.plan_only:
            print("WARNING: no --camera-url, so nothing checks that the gate really is where --gate-ahead "
                  "puts it.")
    cam = manifest_raw.get("camera_pose_usd", {}) if isinstance(manifest_raw, dict) else {}
    if cam.get("position") is not None:
        drift = float(np.linalg.norm(np.asarray(cam["position"])[:2] - start_enu[:2]))
        if drift > args.max_start_drift:
            print(f"WARNING: the drone is {drift:.2f} m (horizontally) from where the camera was when "
                  f"the gates were spawned; check the plan below before flying.")

    # ---- plan ----
    course = None
    if args.replan:
        import course_replan
        course = course_replan.CourseReplanner(specs, start_enu, heading_enu, args.v_max, args.a_max,
                                               standoff=args.standoff, finish_dist=args.finish_dist,
                                               yaw_mode=args.yaw_mode, cap_m=args.replan_cap)
        first = course.first_plan(0.0, start_enu)
        if first is None:
            print("REFUSING: the replanner made no plan.")
            return 2
        traj, wps, ref = first.traj, first.wps, first.ref
        print(f"[replan] in-flight replanning ON: camera fixes within {args.replan_cap} m of a taped gate and "
              f"6 m of the drone correct the course; replans from the current setpoint, none within "
              f"{args.standoff + 0.8:.1f} m of the next gate")
    else:
        traj, wps, ref = plan_course(gates, start_enu, heading_enu, args.v_max, args.a_max, yaw_mode=args.yaw_mode,
                                     standoff=args.standoff, finish_dist=args.finish_dist)
    sp = Setpoints(traj, ref)
    v_pk, a_pk = plan_peaks(traj)
    print(f"[plan] {len(wps)} waypoints, {traj.n_seg} segments, {traj.duration:.2f} s, "
          f"peak speed {v_pk:.2f} m/s, peak accel {a_pk:.2f} m/s^2 (limits {args.v_max} / {args.a_max})")
    ok, lines = planned_report(traj, gates)
    print("[plan] planned trajectory vs TRUE gates:")
    for line in lines:
        print("  " + line)
    if not ok:
        print("REFUSING: the plan does not pass every gate.")
        return 2

    write_plan_csv(os.path.join(args.out_dir, "plan_reference.csv"), sp)
    if os.path.abspath(gates_path) != os.path.abspath(os.path.join(args.out_dir, "test_gates.json")):
        shutil.copyfile(gates_path, os.path.join(args.out_dir, "test_gates.json"))
    print(f"[plan] wrote {args.out_dir}/plan_reference.csv")
    if args.plan_only:
        return 0

    # ---- fly ----
    if not args.yes:
        what = (f"this {traj.duration:.1f} s trajectory in OFFBOARD (time scale {args.time_scale:g}, "
                f"~{traj.duration / args.time_scale:.0f} s wall)")
        if reposition_m is not None:
            what = f"{reposition_m:.1f} m back to the start at {args.reposition_speed} m/s, then {what}"
        reply = ask(f"Fly {what}? [y/N] ").strip().lower()
        if reply not in ("y", "yes"):
            print("not flying.")
            return 0
    runner = OffboardRun(link, sp, rate_hz=args.rate, hover_s=args.hover_s, max_error=args.max_error,
                         stale_s=args.stale_s, time_scale=args.time_scale,
                         reposition_speed=args.reposition_speed if args.reposition else None,
                         baro=not args.no_baro_check,
                         max_accel=args.max_accel if args.max_accel is not None else args.a_max + 3.0,
                         end=args.end,
                         replan=ReplanFollower(course, link, args.camera_url, args.time_scale, clock=clock,
                                               threaded=not args.replan_sync)
                         if course is not None else None,
                         clock=clock, sleep=sleep)
    print(f"[failsafe] cancel and LAND if the velocity changes faster than {runner.accel.max_accel:.1f} m/s^2 "
          f"for {runner.accel.sustain:.1f} s")
    if args.no_baro_check:
        print("WARNING: --no-baro-check: PX4's height is NOT cross-checked against the barometer in flight.")
    status = runner.execute()
    print(f"\n[flight] {status}")

    summary = flight_summary(runner.rows, gates)
    summary["gates_scored_against"] = "the gates as planned before takeoff"
    if course is not None:
        # With --replan the gates the drone aimed at are the camera-corrected ones. Scoring PX4's path
        # against the taped gates reported "gate_2 MISSED" in Isaac (2026-12-01) for a gate the drone
        # actually passed with 0.37 m to spare. Keep the taped scoring too, for comparison.
        corrected = flight_summary(runner.rows, [mg.as_gate() for mg in course.map.gates])
        summary.update({"crossings_vs_taped": summary["crossings"], "gates_passed_vs_taped": summary["gates_passed"],
                        "crossings": corrected["crossings"], "gates_passed": corrected["gates_passed"],
                        "gates_scored_against": "the camera-corrected gate map"})
    write_log_csv(os.path.join(args.out_dir, "flight_log.csv"), runner.rows)
    summary.update({"status": status, "handoff": getattr(runner, "handoff", None), "start_enu": start_enu.tolist(),
                    "heading_enu_deg": math.degrees(heading_enu), "plan_duration_s": traj.duration,
                    "plan_peak_speed": v_pk, "plan_peak_accel": a_pk,
                    "v_max": args.v_max, "a_max": args.a_max, "rate_hz": args.rate,
                    "time_scale": args.time_scale, "reposition_m": reposition_m})
    if course is not None:
        f = runner.replan
        summary["replan"] = {
            "plans": [{"tau": round(t, 2), "reason": r, "ms": round(ms, 1)} for t, r, ms in course.replans],
            "gate_shift_m": {n: [round(float(v), 3) for v in off] for n, off, _ in course.gate_offsets()},
            "gate_sightings": {n: int(k) for n, _, k in course.gate_offsets()},
            "fixes_used": course.n_used, "fixes_too_far": course.n_far, "fixes_off_course": course.n_off_course,
            "camera_reads": f.n_cam_reads, "camera_errors": f.n_cam_errors, "worker_error": f.worker_error,
            "replans_late": f.n_late, "final_lead_s": round(f.lead, 2),
            "passes": [(round(t, 2), how) for t, _, _, how in course.replanner.passes]}
        ms = [m for _, _, m in course.replans[1:]]
        print(f"[replan] {len(course.replans) - 1} in-flight replans" +
              (f", {np.median(ms):.0f} ms median / {max(ms):.0f} ms max" if ms else "") +
              f"; {course.n_used} camera fixes used ({course.n_off_course} off-course, {course.n_far} too far)")
        for n, off, k in course.gate_offsets():
            print(f"[replan] {n}: moved {np.linalg.norm(off):.2f} m from the plan's start position "
                  f"({k} sightings)")
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[flight] FLOWN path (PX4's own estimate) vs {summary['gates_scored_against']}:")
    for line in summary["crossings"]:
        print("  " + line)
    if "crossings_vs_taped" in summary:
        print("[flight] the same path vs the taped gates (for comparison):")
        for line in summary["crossings_vs_taped"]:
            print("  " + line)
    print("[flight] NOTE: this is scored in PX4's frame, which drifts with the optical flow. It cannot see the "
          "drift, so a pass here is not proof the drone went through: check the video, or measure.")
    if summary["err_mean_m"] is not None:
        print(f"[flight] tracking error mean {summary['err_mean_m']:.3f} m, max {summary['err_max_m']:.3f} m")
    ratio = summary["sim_speed_ratio"]
    if ratio is not None:
        print(f"[flight] measured sim speed: {ratio:.2f}x real time (this run used --time-scale "
              f"{args.time_scale:g})")
        if abs(ratio - args.time_scale) > 0.1 * max(ratio, 1e-6):
            print(f"[flight] -> next run: --time-scale {ratio:.2f}")
    print(f"[flight] {'ALL GATES PASSED' if summary['gates_passed'] else 'NOT ALL GATES PASSED'} "
          f"(in PX4's frame, vs {summary['gates_scored_against']}); log in {args.out_dir}")
    return 0 if status == "completed" else 1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--gates", default=DEFAULT_MANIFEST, help=f"test_gates.json (default {DEFAULT_MANIFEST})")
    ap.add_argument("--gate-ahead", type=float, default=None, metavar="M",
                    help="REAL DRONE: instead of --gates, one gate M metres straight ahead of where the drone "
                         "hovers (hover on the taped start spot, facing the gate, at its center height)")
    ap.add_argument("--gate-from-camera", action="store_true",
                    help="REAL DRONE: instead of --gate-ahead, place one gate where the camera measures it "
                         "(--camera-url; corner fixes over ~1.5 s). Refuses if it is <1 or >4 m ahead, >1 m "
                         "to the side or up/down, or turned >30 deg")
    ap.add_argument("--course-relative", default=None, metavar="JSON",
                    help="REAL DRONE: a taped course (px4/courses/), gates measured from the start spot and "
                         "heading; placed from where the drone hovers when the script starts")
    ap.add_argument("--anchor-camera", action="store_true",
                    help="--course-relative: measure the first gate with the camera (--camera-url) and shift the "
                         "whole course onto it; refuse if it disagrees with the tape by more than the limits")
    ap.add_argument("--replan", action="store_true",
                    help="--course-relative: keep correcting the gates from the camera (--camera-url) and replan the "
                         "min-snap path in flight (px4/course_replan.py)")
    ap.add_argument("--replan-sync", action="store_true",
                    help="--replan: replan inside the control loop instead of a background thread (tests and "
                         "simulators with a fake clock; on the drone a replan would freeze the setpoints)")
    ap.add_argument("--replan-cap", type=float, default=0.5,
                    help="--replan: a gate may move at most this far from its planned position, m (default 0.5)")
    ap.add_argument("--anchor-max-xy", type=float, default=0.5,
                    help="--anchor-camera: largest horizontal shift allowed, m (default 0.5)")
    ap.add_argument("--anchor-max-z", type=float, default=0.3,
                    help="--anchor-camera: largest height shift allowed, m (default 0.3)")
    ap.add_argument("--gate-dz", type=float, default=0.0,
                    help="--gate-ahead: gate center height above the hover height, m (default 0)")
    ap.add_argument("--gate-side", type=float, default=0.8636,
                    help="--gate-ahead: inner opening side, m (default 0.8636, the lab's pink gate)")
    ap.add_argument("--camera-url", default=None,
                    help="--gate-ahead: live_gate_test.py --serve-port's /latest.json, e.g. "
                         "http://192.168.8.1:8091/latest.json; refuse unless the camera sees the gate there")
    ap.add_argument("--camera-tol", type=float, default=0.15,
                    help="--camera-url: allowed difference per axis, m (default 0.15)")
    ap.add_argument("--standoff", type=float, default=1.0,
                    help="pre/post points' distance from each gate, m (default 1)")
    ap.add_argument("--finish-dist", type=float, default=4.0,
                    help="where the plan stops past the last gate, m (default 4; shorter needs more braking)")
    ap.add_argument("--connection", default="udpin:0.0.0.0:14540")
    ap.add_argument("--v-max", type=float, default=2.0, help="planner speed limit, m/s (default 2)")
    ap.add_argument("--a-max", type=float, default=2.0, help="planner accel limit, m/s^2 (default 2)")
    ap.add_argument("--rate", type=float, default=50.0, help="setpoint rate, Hz (default 50)")
    ap.add_argument("--yaw-mode", choices=("velocity", "next_gate"), default="velocity",
                    help="velocity: face the direction of travel; next_gate: look at the next gate "
                         "(keeps the gates in view for an open-loop VIO check)")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="trajectory seconds per wall second = the sim's speed vs real time "
                         "(measured 0.42 on 2026-10-23; each run prints the measured value)")
    ap.add_argument("--hover-s", type=float, default=3.0, help="hover before and after, s (default 3)")
    ap.add_argument("--max-error", type=float, default=1.5,
                    help="abort if the drone is this far from the setpoint, m (default 1.5)")
    ap.add_argument("--stale-s", type=float, default=0.5,
                    help="abort if no position for this long, s (default 0.5)")
    ap.add_argument("--reposition", action="store_true",
                    help="start from the spawn hover pose (from the manifest's camera pose): fly there in a "
                         "straight line in OFFBOARD first, then fly the course")
    ap.add_argument("--reposition-speed", type=float, default=0.5,
                    help="reposition speed, m/s in sim units (scaled by --time-scale; default 0.5)")
    ap.add_argument("--reposition-clearance", type=float, default=0.6,
                    help="refuse if the reposition path passes this close to a gate frame bar, m (default 0.6)")
    ap.add_argument("--min-alt", type=float, default=1.0, help="refuse below this altitude, m (default 1)")
    ap.add_argument("--max-start-drift", type=float, default=1.5,
                    help="warn if the drone is this far from the spawn-time camera, m (default 1.5)")
    ap.add_argument("--out-dir", default=None, help="default /workspace/px4_runs/min_snap_<time>")
    ap.add_argument("--yes", action="store_true", help="do not ask before flying")
    ap.add_argument("--no-baro-check", action="store_true",
                    help="turn off the in-flight height-vs-barometer cross-check (px4/baro_check.py)")
    ap.add_argument("--end", choices=("land", "hold"), default="land",
                    help="after a completed run: land where it stopped (AUTO.LAND, default) or hover there in "
                         "Position mode (hold). Aborts go to Position mode (violent motion: Land).")
    ap.add_argument("--max-accel", type=float, default=None,
                    help="cancel and LAND if PX4's velocity changes faster than this, m/s^2, for 0.3 s "
                         "(px4/accel_check.py; default --a-max + 3)")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip px4/preflight.py's estimator checks (Isaac / SITL without optical flow only)")
    ap.add_argument("--plan-only", action="store_true", help="plan and write the CSV, no PX4 connection")
    ap.add_argument("--start", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="--plan-only start position, ENU m")
    ap.add_argument("--heading", type=float, default=None, help="--plan-only start heading, deg CCW from east")
    return ap


def main():
    args = build_parser().parse_args()
    if (args.v_max <= 0 or args.a_max <= 0 or args.rate <= 0 or not 0 < args.time_scale <= 2
            or not 0 < args.reposition_speed <= 2):
        sys.exit("--v-max, --a-max and --rate must be positive; --time-scale and --reposition-speed in (0, 2]")
    args.out_dir = args.out_dir or default_out_dir()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
