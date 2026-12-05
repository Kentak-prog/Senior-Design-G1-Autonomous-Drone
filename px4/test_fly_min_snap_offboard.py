"""Self-tests. Run: python3 test_fly_min_snap_offboard.py

No pymavlink, no ROS, no vehicle. Covers the frame conversions, planning and
setpoints, and the whole OFFBOARD sequence (enter OFFBOARD, hover, stream the
trajectory, hold, Position-mode / Land hand-off, aborts) against FakePX4 below: a stand-in for
a pymavlink master whose vehicle tracks the setpoints with a simple
first-order model in simulated time. It does NOT prove the real PX4 / MAVLink
link behaves the same way (untested against the cluster).
"""

import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fly_min_snap_offboard as fms

# The 3-gate course spawned in Isaac on 2026-10-23 and the drone's hover pose then.
GATES_3 = {
    "gates": [
        {"name": "gate_0", "x": 5.1644, "y": 0.5666, "z": 3.3667, "yaw_deg": 7.909, "side": 1.5},
        {"name": "gate_1", "x": 8.6018, "y": -3.2453, "z": 3.6556, "yaw_deg": -22.091, "side": 1.5},
        {"name": "gate_2", "x": 13.0455, "y": -2.0747, "z": 3.7681, "yaw_deg": -7.091, "side": 1.5},
    ],
}
START_ENU = np.array([-0.0469, -0.0367, 2.5484])
HEADING_ENU_DEG = -7.24
# Where the last two cluster aborts left the drone: 1.35 m in front of gate_0.
DRIFTED_ENU = np.array([3.814, 0.376, 3.216])
DRIFTED_HEADING_DEG = 6.4


def _camera_pose_for(body_enu, heading_deg):
    """camera_pose_usd as spawn_test_gates.py writes it, for a level drone at body_enu."""
    h = math.radians(heading_deg)
    Rz = np.array([[math.cos(h), -math.sin(h), 0.0], [math.sin(h), math.cos(h), 0.0], [0.0, 0.0, 1.0]])
    T = fms.make_transform(Rz, body_enu) @ fms.T_body_cam_usd_from_mount()
    return {"position": T[:3, 3].tolist(), "R_world_cam_usd": T[:3, :3].tolist()}


GATES_3["camera_pose_usd"] = _camera_pose_for(START_ENU, HEADING_ENU_DEG)

OFFBOARD = fms.PX4_MAIN_OFFBOARD
POSCTL = 3
AUTO = 4


# --------------------------------------------------------------------------
# Fake PX4 (pymavlink master stand-in) with its own simulated clock
# --------------------------------------------------------------------------

class _Msg:
    def __init__(self, kind, **kw):
        self._kind = kind
        self.__dict__.update(kw)

    def get_type(self):
        return self._kind

    def get_srcSystem(self):
        return 1


class FakePX4:
    """Vehicle tracks OFFBOARD setpoints: v = v_ff + gain * (p_sp - p). Emits
    LOCAL_POSITION_NED + ATTITUDE at 50 Hz and HEARTBEAT at 2 Hz."""

    target_system = 1
    target_component = 1

    def __init__(self, start_enu=START_ENU, heading_enu_deg=HEADING_ENU_DEG, gain=4.0,
                 freeze_after=None, mode_switch_after=None, other_component=False, rtf=1.0,
                 drop_mode_requests=0, offboard_loss_s=1.0, offboard_loss_mode=2):
        self.now = 1000.0
        self.pos = fms.enu_to_ned(start_enu)
        self.vel = np.zeros(3)
        self.yaw = fms.yaw_enu_to_ned(math.radians(heading_enu_deg))
        self.mode = POSCTL if start_enu[2] > 0.5 else 0
        self.armed = start_enu[2] > 0.5
        self.gain = gain
        self.sp = None
        self.sp_times = []
        self.offboard_since = None
        self.freeze_after = freeze_after          # vehicle stops responding N s after OFFBOARD
        self.mode_switch_after = mode_switch_after  # "pilot" switches to POSCTL N s after OFFBOARD
        self.other_component = other_component      # also emit a non-autopilot heartbeat (mode 0, disarmed)
        # Sim speed vs the wall clock. Velocity is reported in sim units but the
        # position only advances rtf x as fast per wall second (Isaac at 0.42x,
        # PX4 lockstep off, 2026-10-23).
        self.rtf = rtf
        self.loiter_commands = 0                   # accepted hand-off requests (Position or Land)
        # Like the real drone indoors (2026-11-28): no global position, so PX4 rejects Hold (AUTO.LOITER);
        # Position mode needs the RC link.
        self.global_position = False
        self.rc = True
        self.offboard_commands = 0
        self.sub = 0
        # Mode requests (Hold / Land) the "link" loses before one gets through (2026-11-24: one was lost)
        self.drop_mode_requests = drop_mode_requests
        self.mode_requests = 0
        # PX4's offboard-loss failsafe: in OFFBOARD with no setpoint for COM_OF_LOSS_T s -> this mode
        self.offboard_loss_s, self.offboard_loss_mode = offboard_loss_s, offboard_loss_mode
        self.offboard_loss_failsafe = False
        # What px4/preflight.py reads, all healthy by default (the 2026-11-25 optical-flow setup with the
        # VIO switched off); tests break one thing at a time.
        self.params = {"EKF2_HGT_REF": 0, "EKF2_EV_CTRL": 0, "EKF2_OF_CTRL": 1, "EKF2_OF_QMIN": 30,
                       "EKF2_RNG_CTRL": 1}
        self.est_flags = 0x033e                      # what the real PX4 reports (no attitude bit)
        self.est_ratios = (0.03, 0.10, 0.01)         # vel, pos xy, pos z
        self.sys_health = 0x200000 | 0x8             # AHRS + barometer healthy
        self.flow_quality = 70                       # None: no OPTICAL_FLOW_RAD
        self.rangefinder = True
        self.ground_z_enu = 0.0                      # floor height in the local frame
        self.z_drift = 0.0                           # m/s of estimated-height drift while not in OFFBOARD
        self.next_status = self.now
        # Barometer (SCALED_PRESSURE) reads the TRUE height = the estimate + true_offset. runaway_rate
        # makes the truth climb away from the estimate in OFFBOARD (2026-11-24: a stale VIO height).
        self.baro = True
        self.baro_noise = 0.0                        # m, std
        self.runaway_rate = 0.0                      # m/s
        self.true_offset = 0.0
        self.next_baro = self.now
        self._rng = np.random.RandomState(1)
        # A real, sudden velocity change (hit, motor problem): kick_at s into OFFBOARD the drone stops
        # following PX4 and accelerates at kick_accel m/s^2 along north for kick_s; then control resumes.
        self.kick_at, self.kick_accel, self.kick_s = None, 0.0, 0.5
        # Optical-flow-like drift: while in OFFBOARD the ESTIMATE slides away from the truth at drift_rate
        # (ENU m/s). PX4 reports and controls on the estimate; self.pos stays the truth. truth_log keeps the
        # true path (time, ENU) every 0.02 s for scoring.
        self.drift_rate = np.zeros(3)
        self.drift = np.zeros(3)
        self.truth_log = []
        self._next_truth = self.now
        self.queue = []
        self.next_pos_msg = self.now
        self.next_hb = self.now
        self.mav = self

    # clock --------------------------------------------------------------
    def clock(self):
        return self.now

    def sleep(self, dt):
        dt = max(float(dt), 0.0)
        steps = max(1, int(round(dt / 0.005))) if dt > 0 else 0
        for _ in range(steps):
            self._step(dt / steps)

    def _step(self, h):
        self.now += h
        in_off = self.mode == OFFBOARD
        t_off = None if self.offboard_since is None else self.now - self.offboard_since
        if in_off and self.mode_switch_after is not None and t_off > self.mode_switch_after:
            self.mode = POSCTL
            in_off = False
        if in_off and self.sp_times and self.now - self.sp_times[-1] > self.offboard_loss_s:
            self.mode, self.sub, in_off = self.offboard_loss_mode, 0, False
            self.offboard_loss_failsafe = True
        frozen = self.freeze_after is not None and t_off is not None and t_off > self.freeze_after
        kicked = in_off and self.kick_at is not None and self.kick_at <= t_off < self.kick_at + self.kick_s
        if kicked:
            self.vel = self.vel + np.array([self.kick_accel * h, 0.0, 0.0])
        elif in_off and self.sp is not None and not frozen:
            p_sp, v_ff, yaw = self.sp
            self.vel = v_ff + self.gain * (p_sp - self._est_ned())
            self.yaw = yaw
        else:
            self.vel = np.zeros(3)
        self.pos = self.pos + self.vel * h * self.rtf
        if in_off and np.any(self.drift_rate):
            self.drift = self.drift + self.drift_rate * h
        if self.now >= self._next_truth:
            self.truth_log.append((self.now, fms.ned_to_enu(self.pos).copy()))
            self._next_truth = self.now + 0.02
        if not in_off and self.z_drift:
            self.pos[2] -= self.z_drift * h            # NED: the estimate creeps "up" (barometer warm-up)
        if in_off and self.runaway_rate:
            self.true_offset += self.runaway_rate * h  # truth climbs away from what PX4 believes

    def _est_ned(self):
        return self.pos + fms.enu_to_ned(self.drift)

    # pymavlink master API ----------------------------------------------
    def recv_match(self, blocking=False):
        if not self.queue:
            if self.now >= self.next_pos_msg:
                est = self._est_ned()
                self.queue.append(_Msg("LOCAL_POSITION_NED", x=est[0], y=est[1], z=est[2],
                                       vx=self.vel[0], vy=self.vel[1], vz=self.vel[2]))
                self.queue.append(_Msg("ATTITUDE", yaw=self.yaw, roll=0.0, pitch=0.0))
                self.next_pos_msg = self.now + 0.02
            if self.now >= self.next_hb:
                self.queue.append(_Msg("HEARTBEAT", autopilot=fms.MAV_AUTOPILOT_PX4,
                                       base_mode=128 if self.armed else 0,
                                       custom_mode=(self.mode << 16) | (self.sub << 24)))
                if self.other_component:   # after PX4's, so it is the one a naive reader keeps
                    self.queue.append(_Msg("HEARTBEAT", autopilot=8, base_mode=0, custom_mode=0))
                self.next_hb = self.now + 0.5
            if self.now >= self.next_status:
                vx, vy, vz = self.est_ratios
                self.queue.append(_Msg("ESTIMATOR_STATUS", flags=self.est_flags, vel_ratio=vx,
                                       pos_horiz_ratio=vy, pos_vert_ratio=vz))
                self.queue.append(_Msg("SYS_STATUS", onboard_control_sensors_present=0x200000 | 0x8,
                                       onboard_control_sensors_enabled=0x200000 | 0x8,
                                       onboard_control_sensors_health=self.sys_health))
                if self.flow_quality is not None:
                    self.queue.append(_Msg("OPTICAL_FLOW_RAD", quality=self.flow_quality))
                if self.rangefinder:
                    above = float(fms.ned_to_enu(self.pos)[2] - self.ground_z_enu) + 0.02
                    self.queue.append(_Msg("DISTANCE_SENSOR", current_distance=int(round(above * 100)),
                                           min_distance=2, max_distance=600))
                self.next_status = self.now + 0.1
            if self.baro and self.now >= self.next_baro:
                h_true = float(fms.ned_to_enu(self.pos)[2]) + self.true_offset + 100.0
                h_true += float(self._rng.normal(0, self.baro_noise)) if self.baro_noise else 0.0
                press = 1013.25 * (1 - h_true / 44330.77) ** (1 / 0.190263)
                self.queue.append(_Msg("SCALED_PRESSURE", press_abs=press))
                self.next_baro = self.now + 0.05
        return self.queue.pop(0) if self.queue else None

    # mav.* senders
    def set_position_target_local_ned_send(self, t_boot, ts, tc, frame, mask, x, y, z,
                                           vx, vy, vz, ax, ay, az, yaw, yaw_rate):
        assert frame == fms.MAV_FRAME_LOCAL_NED
        v_ff = np.zeros(3) if mask & fms.IGN_VX else np.array([vx, vy, vz])
        self.sp = (np.array([x, y, z]), v_ff, yaw)
        if not self.sp_times:
            self.sp_first_pos = np.array([x, y, z])
        self.sp_times.append(self.now)

    def param_request_read_send(self, ts, tc, param_id, index):
        name = param_id.decode() if isinstance(param_id, bytes) else param_id
        if name in self.params and self.params[name] is not None:
            v = self.params[name]
            if isinstance(v, int):          # MAVLink bytewise int encoding, as PX4 sends it
                import struct
                value, ptype = struct.unpack("<f", struct.pack("<i", v))[0], 6
            else:
                value, ptype = float(v), 9
            self.queue.append(_Msg("PARAM_VALUE", param_id=name, param_value=value, param_type=ptype))

    def command_long_send(self, ts, tc, cmd, conf, p1, p2, p3, *rest):
        if cmd == 176 and int(p2) == OFFBOARD:
            self.offboard_commands += 1
            recent = [t for t in self.sp_times if self.now - t <= 1.0]
            if len(recent) >= 10 and self.mode != OFFBOARD:      # PX4 wants setpoints streaming first
                self.mode = OFFBOARD
                self.offboard_since = self.now
        elif cmd == 176 and int(p2) in (AUTO, POSCTL):
            self.mode_requests += 1
            if self.drop_mode_requests > 0:              # lost on the way
                self.drop_mode_requests -= 1
                return
            if int(p2) == AUTO and int(p3) == fms.PX4_SUB_AUTO_LOITER and not self.global_position:
                self.hold_rejected = getattr(self, "hold_rejected", 0) + 1   # "temporarily rejected"
                return
            if int(p2) == POSCTL and not self.rc:
                return
            self.loiter_commands += 1
            self.mode, self.sub = int(p2), (int(p3) if int(p2) == AUTO else 0)


def _args(tmp, extra=()):
    path = os.path.join(tmp, "test_gates.json")
    with open(path, "w") as f:
        json.dump(GATES_3, f)
    return fms.build_parser().parse_args(["--gates", path, "--out-dir", os.path.join(tmp, "run"),
                                          "--hover-s", "1.0", *extra])


def _fly(fake, extra=("--yes",), ask=lambda _: "y"):
    tmp = tempfile.mkdtemp()
    args = _args(tmp, extra)
    link = fms.PX4Link(fake, clock=fake.clock)
    rc = fms.run(args, link=link, clock=fake.clock, sleep=fake.sleep, ask=ask)
    return rc, args.out_dir


def _quiet(fn, *a, **kw):
    """Run fn with stdout silenced (the planner and the flight are chatty)."""
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **kw)
    return out, buf.getvalue()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_import_without_pymavlink():
    assert "pymavlink" not in sys.modules
    assert fms.TYPE_MASK_POS_VEL_ACC_YAW == 2048 and fms.TYPE_MASK_HOLD == 2552
    print("  imports without pymavlink; type masks 2048 / 2552  OK")


def test_yaw_conversions():
    cases = [(0.0, 90.0), (90.0, 0.0), (180.0, -90.0), (-90.0, 180.0), (-7.24, 97.24)]
    for enu, ned in cases:
        got = math.degrees(fms.yaw_enu_to_ned(math.radians(enu)))
        assert abs(((got - ned) + 180) % 360 - 180) < 1e-9, (enu, ned, got)
    for a in np.linspace(-3.1, 3.1, 25):
        assert abs(fms.wrap_pi(fms.yaw_ned_to_enu(fms.yaw_enu_to_ned(a)) - a)) < 1e-12
    print("  ENU<->NED yaw (east=90 deg NED, north=0, round trip)  OK")


def test_position_conversion():
    p = np.array([1.0, 2.0, 3.0])
    assert np.allclose(fms.enu_to_ned(p), [2.0, 1.0, -3.0])
    assert np.allclose(fms.ned_to_enu(fms.enu_to_ned(p)), p)
    print("  ENU (x east, y north, z up) -> NED (north, east, down)  OK")


def _plan(v_max=2.0, a_max=2.0):
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "g.json")
    with open(path, "w") as f:
        json.dump(GATES_3, f)
    gates = fms.gates_from_manifest(path)
    (traj, wps, ref), _ = _quiet(fms.plan_course, gates, START_ENU, math.radians(HEADING_ENU_DEG), v_max, a_max)
    return gates, traj, ref


def test_plan_limits_and_gates():
    gates, traj, _ = _plan()
    v, a = fms.plan_peaks(traj)
    assert v <= 2.0 * 1.03 and a <= 2.0 * 1.03, (v, a)
    ok, lines = fms.planned_report(traj, gates)
    assert ok, lines
    print(f"  plan from the hover pose: {traj.duration:.1f} s, peak {v:.2f} m/s / {a:.2f} m/s^2, "
          f"all 3 gates  OK")


def test_yaw_mode_next_gate_keeps_gates_in_view():
    gates, traj, ref_v = _plan()
    (_, wps, ref_g), _ = _quiet(fms.plan_course, gates, START_ENU, math.radians(HEADING_ENU_DEG), 2.0, 2.0,
                                yaw_mode="next_gate")

    def worst_off_axis(ref):
        worst = 0.0
        for k in range(0, ref.states.shape[1], 20):
            p, yaw = ref.states[0:3, k], ref.states[5, k]
            ahead = [g for g in gates if (p - g.center) @ g.normal < -0.3]     # gates not yet reached
            if not ahead:
                break
            d = ahead[0].center - p
            worst = max(worst, abs(math.degrees(fms.wrap_pi(math.atan2(d[1], d[0]) - yaw))))
        return worst
    wv, wg = worst_off_axis(ref_v), worst_off_axis(ref_g)
    assert wg < 30.0 < wv, (wg, wv)                  # 30 deg = half the camera's horizontal FOV
    try:
        fms.plan_course(gates, START_ENU, 0.0, 2.0, 2.0, yaw_mode="sideways")
        raise AssertionError("bad yaw_mode accepted")
    except ValueError:
        pass
    print(f"  --yaw-mode next_gate: next gate at most {wg:.1f} deg off the nose (velocity yaw: {wv:.0f} deg)  OK")


def test_setpoints():
    _, traj, ref = _plan()
    sp = fms.Setpoints(traj, ref)
    s0 = sp.at(0.0)
    assert np.allclose(s0["pos_enu"], START_ENU, atol=1e-6)
    assert np.allclose(s0["vel_enu"], 0.0, atol=1e-6)
    assert abs(math.degrees(s0["yaw_enu"]) - HEADING_ENU_DEG) < 0.5
    assert np.allclose(s0["pos_ned"], fms.enu_to_ned(START_ENU), atol=1e-6)
    end = sp.at(sp.duration + 5.0)
    assert np.allclose(end["vel_enu"], 0.0) and np.allclose(end["acc_enu"], 0.0)
    assert np.allclose(end["pos_enu"], traj.evaluate(traj.duration, 0))
    ts = np.arange(0.0, sp.duration, 0.02)
    p = np.array([sp.at(t)["pos_enu"] for t in ts])
    assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) < 2.1 * 0.02 * 1.05   # no jumps at 2 m/s
    print("  setpoints start at the hover pose, hold the end, no jumps  OK")


def test_full_flight_against_fake_px4():
    fake = FakePX4()
    (rc, out_dir), log = _quiet(_fly, fake)
    assert rc == 0, log
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert s["status"] == "completed" and s["gates_passed"], s
    assert s["err_max_m"] < 0.5, s
    assert fake.loiter_commands >= 1 and fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND
    for name in ("plan_reference.csv", "flight_log.csv", "summary.json", "test_gates.json"):
        assert os.path.exists(os.path.join(out_dir, name)), name
    rate = len(fake.sp_times) / (fake.sp_times[-1] - fake.sp_times[0])
    assert 45.0 < rate < 55.0, rate
    print(f"  fake PX4: OFFBOARD -> trajectory -> LAND, all gates passed, "
          f"err max {s['err_max_m']:.2f} m, setpoints {rate:.0f} Hz  OK")


def test_abort_on_tracking_error():
    fake = FakePX4(freeze_after=4.0)          # 1 s hover, then ~3 s into the trajectory it stops
    (rc, out_dir), log = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and s["status"].startswith("aborted: tracking error"), s["status"]
    assert fake.loiter_commands >= 1
    assert fake.mode == POSCTL
    print(f"  vehicle stops responding -> '{s['status'][:40]}...' + Position mode  OK")


def test_abort_when_px4_leaves_offboard():
    fake = FakePX4(mode_switch_after=3.0)
    (rc, out_dir), _ = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and s["status"].startswith("aborted: PX4 left OFFBOARD"), s["status"]
    # The pilot took over: the script must NOT pull PX4 back into Hold (it used to send Hold 5x here)
    assert fake.mode_requests == 0 and fake.mode == POSCTL, (fake.mode_requests, fake.mode)
    assert s["handoff"]["confirmed"] is False and "nothing to hand off" in s["handoff"]["message"]
    print("  pilot switched mode mid-flight -> abort, and NO Hold request (pilot keeps control)  OK")


def test_baro_runaway_aborts_the_course():
    fake = FakePX4()
    fake.runaway_rate, fake.baro_noise = 0.4, 0.2
    (rc, out_dir), log = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and "barometer" in s["status"] and "PILOT: PX4's height may be WRONG" in log, s["status"]
    assert s["handoff"]["confirmed"] and fake.mode == POSCTL
    print(f"  truth drifts 0.4 m/s from PX4's height mid-course: aborted ({s['status'][9:60]}...), "
          f"pilot alarm, Position confirmed  OK")


def test_baro_noise_is_quiet_on_the_course():
    fake = FakePX4()
    fake.baro_noise = 0.3
    (rc, out_dir), log = _quiet(_fly, fake)
    assert rc == 0, log[-800:]
    (rc, _), log = _quiet(_fly, FakePX4(), extra=("--yes", "--no-baro-check"))
    assert rc == 0 and "--no-baro-check" in log
    print("  noisy (0.3 m) barometer over the 3-gate course: no false alarm; --no-baro-check warns  OK")


def test_velocity_jump_cancels_and_lands():
    fake = FakePX4()
    fake.kick_at, fake.kick_accel = 3.0, 10.0            # mid-trajectory: 10 m/s^2 for 0.5 s
    (rc, out_dir), log = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and "velocity changing" in s["status"] and "flight CANCELLED" in log, s["status"]
    assert s["handoff"]["confirmed"] and fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND, s["handoff"]
    assert "[failsafe] cancel and LAND" in log and "5.0 m/s^2" in log        # --a-max 2 + 3
    print(f"  10 m/s^2 kick mid-course: cancelled ({s['status'][9:58]}...), LAND confirmed  OK")


def test_ignores_other_components_heartbeats():
    # 2026-10-23 dry run: the first heartbeat on 14540 came from component 0.
    # A non-autopilot heartbeat (mode 0, disarmed) interleaved with PX4's must
    # not read as "not armed" or "PX4 left OFFBOARD".
    fake = FakePX4(other_component=True)
    (rc, out_dir), log = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 0 and s["status"] == "completed" and s["gates_passed"], (s["status"], log[-500:])
    assert "armed=True" in log
    print("  non-autopilot heartbeats interleaved: still armed, completes  OK")


def test_slow_sim_reproduces_the_abort():
    # 2026-10-23 cluster run: sim at 0.42x real time, setpoints on the wall
    # clock -> tracking error 1.52 m at t=2.24 s -> abort. gain 1.0 ~ PX4's
    # MPC_XY_P (0.95); the default fake gain of 4 catches up and hides it.
    fake = FakePX4(rtf=0.42, gain=1.0)
    (rc, out_dir), log = _quiet(_fly, fake)
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and s["status"].startswith("aborted: tracking error"), s["status"]
    assert abs(s["sim_speed_ratio"] - 0.42) < 0.05, s["sim_speed_ratio"]
    assert "--time-scale 0.4" in log
    print(f"  sim at 0.42x, no time scale -> '{s['status'][:30]}...', measured ratio "
          f"{s['sim_speed_ratio']:.2f}, suggests --time-scale  OK")


def test_time_scale_matches_slow_sim():
    fake = FakePX4(rtf=0.42, gain=1.0)
    (rc, out_dir), _ = _quiet(_fly, fake, extra=("--yes", "--time-scale", "0.42"))
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 0 and s["status"] == "completed" and s["gates_passed"], s
    assert s["err_max_m"] < 0.5 and abs(s["sim_speed_ratio"] - 0.42) < 0.05, s
    print(f"  sim at 0.42x with --time-scale 0.42 -> completed, all gates, err max {s['err_max_m']:.2f} m  OK")


def test_sim_speed_ratio():
    t = np.arange(0.0, 2.0, 0.02)
    v = np.tile([1.0, 0.0, 0.5], (len(t), 1))
    p = 0.42 * t[:, None] * v                    # covers 0.42x what the velocity implies
    assert abs(fms.sim_speed_ratio(t, p, v) - 0.42) < 1e-6
    assert abs(fms.sim_speed_ratio(t, t[:, None] * v, v) - 1.0) < 1e-6
    assert fms.sim_speed_ratio(t, np.zeros_like(v), np.zeros_like(v)) is None   # hovering: no signal
    print("  sim speed ratio: 0.42 / 1.0 / None when not moving  OK")


def test_spawn_body_pose_round_trip():
    pos, yaw = fms.spawn_body_pose(GATES_3)
    assert np.allclose(pos, START_ENU, atol=1e-9) and abs(math.degrees(yaw) - HEADING_ENU_DEG) < 1e-9
    try:
        fms.spawn_body_pose({"gates": [], "camera_pose_usd": {"position": [0, 0, 1]}})
        raise AssertionError("expected ValueError without R_world_cam_usd")
    except ValueError:
        pass
    print("  spawn hover pose recovered from camera_pose_usd through the mount  OK")


def test_straight_move():
    a, b = np.array([0.0, 0.0, 1.0]), np.array([4.0, 0.0, 1.0])
    m0 = fms.straight_move(a, b, 0.0, 0.0, 0.5, 0.0)
    assert np.allclose(m0["pos"], a) and np.allclose(m0["vel"], [0.5, 0, 0]) and m0["duration"] == 8.0
    m1 = fms.straight_move(a, b, math.radians(170), math.radians(-170), 0.5, 4.0)
    assert np.allclose(m1["pos"], [2.0, 0, 1]) and abs(abs(math.degrees(m1["yaw"])) - 180.0) < 1e-6
    m2 = fms.straight_move(a, b, 0.0, 1.0, 0.5, 99.0)
    assert np.allclose(m2["pos"], b) and np.allclose(m2["vel"], 0.0) and m2["done"] and m2["yaw"] == 1.0
    print("  straight move: constant speed, short-way yaw (170 -> -170 via 180), holds the end  OK")


def _gates3():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "g.json")
    with open(path, "w") as f:
        json.dump(GATES_3, f)
    return fms.gates_from_manifest(path)


def test_path_frame_clearance():
    gates = _gates3()
    c_back = dict(fms.path_frame_clearance(DRIFTED_ENU, START_ENU, gates))
    assert c_back["gate_0"] > 1.2, c_back                     # in front of gate_0, flying away from it
    g0 = gates[0]
    behind = g0.center + 1.5 * g0.normal
    through = dict(fms.path_frame_clearance(behind, g0.center - 1.5 * g0.normal, gates))
    assert abs(through["gate_0"] - 0.75) < 0.02, through        # dead centre of a 1.5 m opening
    near_bar = g0.center + 1.8 * g0.normal + 0.7 * g0.x_axis
    clip = dict(fms.path_frame_clearance(near_bar, near_bar - 3.6 * g0.normal, gates))
    assert clip["gate_0"] < 0.1, clip                          # 5 cm inside the frame edge
    print(f"  frame clearance: back to start {c_back['gate_0']:.2f} m, through the centre 0.75 m, "
          f"grazing a bar {clip['gate_0']:.2f} m  OK")


def test_reposition_then_fly_from_drifted_pose():
    fake = FakePX4(start_enu=DRIFTED_ENU, heading_enu_deg=DRIFTED_HEADING_DEG)
    drifted_ned = fake.pos.copy()
    (rc, out_dir), log = _quiet(_fly, fake, extra=("--yes", "--reposition"))
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 0 and s["status"] == "completed" and s["gates_passed"], (s, log[-800:])
    assert abs(s["reposition_m"] - np.linalg.norm(DRIFTED_ENU - START_ENU)) < 1e-6
    assert np.allclose(s["start_enu"], START_ENU, atol=1e-9)
    # entering OFFBOARD held the drone where it was (no jump towards the start)
    assert np.allclose(fake.sp_first_pos, drifted_ned, atol=1e-6), fake.sp_first_pos
    with open(os.path.join(out_dir, "flight_log.csv")) as f:
        phases = [line.split(",")[0] for line in f.readlines()[1:]]
    assert phases.index("reposition") < phases.index("settle") < phases.index("hover") < phases.index("trajectory")
    print(f"  drifted 1.35 m before gate_0 -> hold, reposition {s['reposition_m']:.2f} m, settle, "
          f"fly: all gates, err max {s['err_max_m']:.2f} m  OK")


def test_reposition_with_slow_sim():
    fake = FakePX4(start_enu=DRIFTED_ENU, heading_enu_deg=DRIFTED_HEADING_DEG, rtf=0.44, gain=1.0)
    (rc, out_dir), log = _quiet(_fly, fake, extra=("--yes", "--reposition", "--time-scale", "0.44"))
    with open(os.path.join(out_dir, "summary.json")) as f:
        s = json.load(f)
    assert rc == 0 and s["status"] == "completed" and s["gates_passed"], (s["status"], log[-800:])
    print(f"  same at 0.44x sim with --time-scale 0.44 -> completed, err max {s['err_max_m']:.2f} m  OK")


def test_reposition_refuses_path_through_a_bar():
    g0 = _gates3()[0]
    start = g0.center + 1.8 * g0.normal + 0.7 * g0.x_axis     # behind gate_0, lined up with a bar
    fake = FakePX4(start_enu=start, heading_enu_deg=HEADING_ENU_DEG)
    (rc, _), log = _quiet(_fly, fake, extra=("--yes", "--reposition"))
    assert rc == 2 and "REFUSING: the reposition path passes" in log and fake.offboard_commands == 0, log[-600:]
    print("  reposition path grazing gate_0's frame -> refused before OFFBOARD  OK")


def test_reposition_needs_camera_pose():
    fake = FakePX4(start_enu=DRIFTED_ENU)
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "test_gates.json")
    with open(path, "w") as f:
        json.dump({"gates": GATES_3["gates"]}, f)
    args = fms.build_parser().parse_args(["--gates", path, "--out-dir", os.path.join(tmp, "run"),
                                          "--yes", "--reposition"])
    rc, log = _quiet(fms.run, args, link=fms.PX4Link(fake, clock=fake.clock), clock=fake.clock,
                     sleep=fake.sleep)
    assert rc == 2 and "REFUSING --reposition" in log and fake.offboard_commands == 0
    print("  --reposition without camera_pose_usd in the manifest -> refused  OK")


def test_refuses_on_ground():
    fake = FakePX4(start_enu=np.array([0.0, 0.0, 0.1]))
    (rc, _), log = _quiet(_fly, fake)
    assert rc == 1 and "REFUSING" in log and fake.offboard_commands == 0
    print("  refuses when disarmed on the ground (no OFFBOARD request)  OK")


def test_declining_does_not_fly():
    fake = FakePX4()
    (rc, _), log = _quiet(_fly, fake, extra=(), ask=lambda _: "n")
    assert rc == 0 and "not flying" in log and fake.offboard_commands == 0 and not fake.sp_times
    print("  answering 'n' sends nothing  OK")


def test_plan_only_needs_no_px4():
    tmp = tempfile.mkdtemp()
    args = _args(tmp, ["--plan-only", "--start", *map(str, START_ENU), "--heading", str(HEADING_ENU_DEG)])
    rc, _ = _quiet(fms.run, args)
    assert rc == 0 and os.path.exists(os.path.join(args.out_dir, "plan_reference.csv"))
    assert "pymavlink" not in sys.modules
    print("  --plan-only writes the plan without pymavlink  OK")


# --------------------------------------------------------------------------
# Confirmed hand-off out of OFFBOARD (2026-11-24: one Hold request was lost)
# --------------------------------------------------------------------------

def test_completed_run_lands_by_default():
    fake = FakePX4()
    (rc, out_dir), _ = _quiet(_fly, fake)
    s = json.load(open(os.path.join(out_dir, "summary.json")))
    assert rc == 0 and s["handoff"]["confirmed"], s["handoff"]
    assert fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND and not fake.offboard_loss_failsafe
    fake = FakePX4()
    (rc, out_dir), _ = _quiet(_fly, fake, extra=("--yes", "--end", "hold"))
    assert rc == 0 and fake.mode == POSCTL
    fake = FakePX4(freeze_after=4.0)                     # an abort goes to Position, not Land
    (rc, out_dir), _ = _quiet(_fly, fake)
    assert rc == 1 and fake.mode == POSCTL
    assert not getattr(fake, "hold_rejected", 0)          # never asks for Hold (needs GPS indoors)
    print(f"  completed run: LAND requested and confirmed ({s['handoff']['message']}); --end hold -> Position; "
          f"an abort -> Position  OK")


def test_no_rc_falls_back_to_land():
    fake = FakePX4(freeze_after=4.0)
    fake.rc = False                                      # PX4 refuses Position without the RC link
    (rc, out_dir), log = _quiet(_fly, fake)
    s = json.load(open(os.path.join(out_dir, "summary.json")))
    assert rc == 1 and s["handoff"]["confirmed"] and fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND, s
    assert "Position not accepted" in s["handoff"]["message"] and not fake.offboard_loss_failsafe
    print(f"  abort with no RC link: Position refused, LAND requested and confirmed  OK")


def test_hand_off_retries_lost_requests():
    fake = FakePX4(drop_mode_requests=3)
    (rc, out_dir), _ = _quiet(_fly, fake)
    s = json.load(open(os.path.join(out_dir, "summary.json")))
    assert s["handoff"]["confirmed"] and fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND, s["handoff"]
    assert fake.mode_requests == 4 and not fake.offboard_loss_failsafe
    print("  3 Land requests lost: kept holding and re-asking; the 4th got through, no failsafe  OK")


def test_fake_rejects_hold_like_the_drone():
    fake = FakePX4()
    fake.command_long_send(1, 1, 176, 0, 1, AUTO, fms.PX4_SUB_AUTO_LOITER)
    assert fake.mode != AUTO and fake.hold_rejected == 1
    print("  fake PX4 rejects Hold without a global position, as PX4 did on 2026-11-28  OK")


def test_hand_off_gives_up_to_px4_failsafe():
    fake = FakePX4(drop_mode_requests=10 ** 6)
    (rc, out_dir), log = _quiet(_fly, fake)
    s = json.load(open(os.path.join(out_dir, "summary.json")))
    assert s["handoff"]["confirmed"] is False and "did not confirm" in s["handoff"]["message"], s["handoff"]
    assert "WARNING" in log and fake.mode_requests >= 10        # ~every 0.25 s for 3 s
    fake.sleep(1.5)                                              # script stopped: PX4's own failsafe acts
    assert fake.offboard_loss_failsafe and fake.mode == fake.offboard_loss_mode
    print(f"  every Land request lost: re-asked {fake.mode_requests}x for 3 s, then stopped and said so; "
          f"PX4's offboard-loss failsafe took over  OK")


def test_preflight_in_the_air():
    fake = FakePX4()
    (rc, _), log = _quiet(_fly, fake)
    assert rc == 0 and "[preflight] PASS" in log
    fake = FakePX4()
    fake.params["EKF2_EV_CTRL"] = 13
    (rc, _), log = _quiet(_fly, fake)
    assert rc == 1 and "REFUSING: preflight" in log and fake.offboard_commands == 0 and not fake.sp_times
    print("  hovering: preflight PASS on the healthy setup; VIO still a source -> refused before OFFBOARD  OK")


def test_hand_off_unit_sends_nothing_outside_offboard():
    fake = FakePX4()                      # hovering in Position mode, not OFFBOARD
    link = fms.PX4Link(fake, clock=fake.clock)
    fms.wait_for_pose(link, clock=fake.clock, sleep=fake.sleep)
    ok, msg = fms.hand_off(link, lambda: None, clock=fake.clock, sleep=fake.sleep)
    assert not ok and "nothing to hand off" in msg and fake.mode_requests == 0 and fake.mode == POSCTL
    print("  hand_off outside OFFBOARD sends nothing  OK")


# --------------------------------------------------------------------------
# Real drone, one gate (--gate-ahead, --camera-url, --finish-dist)
# --------------------------------------------------------------------------

LAB_START = np.array([0.4, -0.2, 1.5])     # hovering on the taped spot, VIO-local ENU
LAB_HEADING_DEG = 25.0
SINGLE = ("--yes", "--gate-ahead", "3.0", "--v-max", "1", "--a-max", "1", "--finish-dist", "2",
          "--max-error", "0.5")


def test_gate_ahead_geometry():
    g = fms.gate_ahead(LAB_START, math.radians(LAB_HEADING_DEG), 3.0, dz=0.2)
    h = math.radians(LAB_HEADING_DEG)
    assert np.allclose([g["x"], g["y"], g["z"]], LAB_START + [3 * math.cos(h), 3 * math.sin(h), 0.2])
    assert abs(g["yaw_deg"] - LAB_HEADING_DEG) < 1e-9 and abs(g["side"] - 0.8636) < 1e-9
    # its normal (flight direction) points along the heading: the manifest convention
    from eval_isaac_gates import T_world_gate_from_spec      # on sys.path via fms
    T = T_world_gate_from_spec(g["x"], g["y"], g["z"], g["yaw_deg"])
    assert np.allclose(T[:3, 2], [math.cos(h), math.sin(h), 0.0], atol=1e-9)
    print("  --gate-ahead: 3 m along the heading, facing along it  OK")


def test_single_gate_flight_against_fake_px4():
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    (rc, out), log = _quiet(_fly, fake, extra=SINGLE)
    summary = json.load(open(os.path.join(out, "summary.json")))
    manifest = json.load(open(os.path.join(out, "test_gates.json")))
    assert rc == 0, log[-2000:]
    assert len(manifest["gates"]) == 1 and summary["gates_passed"], summary["crossings"]
    assert summary["plan_peak_speed"] <= 1.0 + 1e-3 and summary["plan_peak_accel"] <= 1.0 + 1e-3
    assert summary["err_max_m"] < 0.5 and fake.loiter_commands >= 1 and fake.sub == fms.PX4_SUB_AUTO_LAND
    # the plan ends 2 m past the gate (--finish-dist), not the default 4
    h = math.radians(LAB_HEADING_DEG)
    end = fms.ned_to_enu(fake.pos)
    past = float((end - LAB_START) @ np.array([math.cos(h), math.sin(h), 0.0])) - 3.0
    assert 1.5 < past < 2.5, past
    print(f"  one gate 3 m ahead at 1 m/s: passed, peak {summary['plan_peak_speed']:.2f} m/s, "
          f"stops {past:.2f} m past the gate, then AUTO.LAND  OK")


def _cam(age=0.2, dets=None):
    return {"age_s": age, "frame": 10, "detections": dets if dets is not None else
            [{"src": "yolo+color", "range_m": 2.94, "x_m": 0.03, "y_m": -0.05, "z_m": 2.93}]}


def test_camera_check():
    ok, msg = fms.camera_check(_cam(), 3.0, 0.0, 0.15)
    assert ok, msg
    assert not fms.camera_check(_cam(age=5.0), 3.0, 0.0, 0.15)[0]                  # stale
    assert not fms.camera_check(_cam(age=None), 3.0, 0.0, 0.15)[0]                 # no frame yet
    assert not fms.camera_check(_cam(dets=[{"src": "bbox", "range_m": 2.9, "x_m": 0.0, "y_m": 0.0,
                                            "z_m": 2.93}]), 3.0, 0.0, 0.15)[0]       # box only: no
    assert not fms.camera_check(_cam(dets=[{"src": "yolo+color", "range_m": 2.6, "x_m": 0.0, "y_m": 0.0,
                                            "z_m": 2.6}]), 3.0, 0.0, 0.15)[0]        # 0.33 m short
    assert not fms.camera_check(_cam(dets=[{"src": "yolo+color", "range_m": 2.95, "x_m": 0.4, "y_m": 0.0,
                                            "z_m": 2.93}]), 3.0, 0.0, 0.15)[0]       # 0.4 m to the side
    assert fms.camera_check(_cam(dets=[{"src": "yolo+color", "range_m": 2.95, "x_m": 0.0, "y_m": -0.3,
                                        "z_m": 2.93}]), 3.0, 0.3, 0.15)[0]           # --gate-dz 0.3: up
    print("  camera check: passes a matching corner fix; refuses stale, box-only, short, sideways  OK")


def test_camera_disagreeing_refuses_before_offboard():
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    real = fms.fetch_camera_gate
    try:
        fms.fetch_camera_gate = lambda url, timeout=3.0: _cam(dets=[
            {"src": "yolo+color", "range_m": 2.2, "x_m": 0.0, "y_m": 0.0, "z_m": 2.2}])
        (rc, _), log = _quiet(_fly, fake, extra=(*SINGLE, "--camera-url", "http://x/latest.json"))
        assert rc == 2 and "REFUSING" in log and fake.offboard_commands == 0 and not fake.sp_times

        def boom(url, timeout=3.0):
            raise OSError("connection refused")
        fms.fetch_camera_gate = boom
        fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
        (rc, _), log = _quiet(_fly, fake, extra=(*SINGLE, "--camera-url", "http://x/latest.json"))
        assert rc == 2 and "could not read" in log and fake.offboard_commands == 0

        fms.fetch_camera_gate = lambda url, timeout=3.0: _cam()
        fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
        (rc, _), log = _quiet(_fly, fake, extra=(*SINGLE, "--camera-url", "http://x/latest.json"))
        assert rc == 0 and "[camera]" in log
    finally:
        fms.fetch_camera_gate = real
    print("  --camera-url: a disagreeing or unreachable camera refuses before OFFBOARD; a matching one flies  OK")


def _cam_frames(n=15, x=-0.46, y=-0.74, z=1.90, nx=-0.16, nz=0.99, jitter=0.01, src="yolo+color", age=0.2):
    """n /latest.json samples like the real camera's on 2026-11-28 (gate 1.90 m ahead, 0.46 m left,
    0.74 m up, turned ~9 deg), one new frame each."""
    rng = np.random.RandomState(3)
    out = []
    for k in range(n):
        j = rng.uniform(-jitter, jitter, 3)
        out.append({"age_s": age, "frame": 100 + k, "detections": [
            {"src": src, "range_m": z, "x_m": x + j[0], "y_m": y + j[1], "z_m": z + j[2],
             "nx": nx, "ny": 0.01, "nz": nz, "reproj_px": 1.0}]})
    return out


def test_gate_from_camera_geometry():
    h = math.radians(LAB_HEADING_DEG)
    spec, msg = fms.gate_from_camera(_cam_frames(jitter=0.0), LAB_START, h)
    assert spec is not None, msg
    fwd, right, up = 1.90 + fms.CAMERA_AHEAD_OF_BODY_M, -0.46, 0.74
    want = LAB_START + [fwd * math.cos(h) + right * math.sin(h), fwd * math.sin(h) - right * math.cos(h), up]
    assert np.allclose([spec["x"], spec["y"], spec["z"]], want, atol=1e-6), (spec, want)
    angle = math.degrees(math.atan2(0.16, 0.99))
    assert abs(spec["yaw_deg"] - (LAB_HEADING_DEG + angle)) < 1e-6
    # the same gate seen from the other side (normal toward the camera) gives the same flight direction
    spec2, _ = fms.gate_from_camera(_cam_frames(jitter=0.0, nx=0.16, nz=-0.99), LAB_START, h)
    assert abs(spec2["yaw_deg"] - spec["yaw_deg"]) < 1e-6
    print(f"  --gate-from-camera: 2026-11-28 camera fix -> gate {fwd:.2f} m ahead, 0.46 m left, 0.74 m up, "
          f"turned {angle:+.1f} deg  OK")


def test_gate_from_camera_refusals():
    h = math.radians(LAB_HEADING_DEG)
    cases = {
        "only 3 camera frames": _cam_frames(n=3),
        "disagree": _cam_frames(jitter=0.3),
        "to the side": _cam_frames(x=1.3),
        "up (allowed": _cam_frames(y=-1.3),
        "ahead (allowed": _cam_frames(z=0.6),
        "turned": _cam_frames(nx=-0.7, nz=0.7),
        "only 0 camera frames": _cam_frames(age=5.0),
    }
    for want, frames in cases.items():
        spec, msg = fms.gate_from_camera(frames, LAB_START, h)
        assert spec is None and want in msg, (want, msg)
    assert fms.gate_from_camera(_cam_frames(src="bbox"), LAB_START, h)[0] is None      # box-only: no fix
    print("  --gate-from-camera refuses: too few frames, disagreeing fixes, >1 m aside/up, <1 m ahead, "
          ">30 deg turned, stale or box-only  OK")


def test_gate_from_camera_flight_against_fake_px4():
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    frames = iter(_cam_frames(n=100))
    real = fms.fetch_camera_gate
    try:
        fms.fetch_camera_gate = lambda url, timeout=3.0: next(frames)
        extra = ("--yes", "--gate-from-camera", "--camera-url", "http://x/latest.json", "--v-max", "0.5",
                 "--a-max", "0.5", "--finish-dist", "2", "--max-error", "0.5")
        (rc, out_dir), log = _quiet(_fly, fake, extra=extra)
        assert rc == 0, log[-1500:]
        s = json.load(open(os.path.join(out_dir, "summary.json")))
        assert s["gates_passed"] and fake.mode == AUTO and fake.sub == fms.PX4_SUB_AUTO_LAND, s
        (rc, _), log = _quiet(_fly, FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG),
                              extra=("--yes", "--gate-from-camera", "--gate-ahead", "2"))
        assert rc == 2 and "REFUSING" in log
        fms.fetch_camera_gate = lambda url, timeout=3.0: _cam_frames(n=1, x=1.5)[0]
        fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
        (rc, _), log = _quiet(_fly, fake, extra=extra)
        assert rc == 2 and "can't place the gate safely" in log and fake.offboard_commands == 0
    finally:
        fms.fetch_camera_gate = real
    print("  --gate-from-camera against the fake PX4: gate placed from the camera, flown through, landed; "
          "unsafe placement or bad flags refused before OFFBOARD  OK")


COURSE2 = {"course_name": "test2", "gates": [
    {"ahead": 3.0, "left": 0.2, "height": 1.5},
    {"ahead": 6.0, "left": -1.0, "height": 1.5, "yaw_deg": -10.0}]}


def _course_file(course=COURSE2):
    path = os.path.join(tempfile.mkdtemp(), "course.json")
    with open(path, "w") as f:
        json.dump(course, f)
    return path


def test_relative_course_specs():
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(COURSE2["gates"], LAB_START, h, floor_z=-0.02)
    for g, rel in zip(specs, COURSE2["gates"]):
        a, l = rel["ahead"], rel["left"]
        want = LAB_START[:2] + [a * math.cos(h) - l * math.sin(h), a * math.sin(h) + l * math.cos(h)]
        assert np.allclose([g["x"], g["y"]], want) and abs(g["z"] - 1.48) < 1e-9, (g, want)
        assert abs(g["yaw_deg"] - (LAB_HEADING_DEG + rel.get("yaw_deg", 0.0))) < 1e-9
    up = fms.relative_course_specs([{"ahead": 2.0, "left": 0.0, "up": 0.3}], LAB_START, h)
    assert abs(up[0]["z"] - (LAB_START[2] + 0.3)) < 1e-9
    try:
        fms.relative_course_specs(COURSE2["gates"], LAB_START, h, floor_z=None)
        raise AssertionError("height without a floor accepted")
    except ValueError:
        pass
    print("  --course-relative: taped ahead/left/height/yaw -> PX4 frame from the start pose  OK")


def test_anchor_course():
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(COURSE2["gates"], LAB_START, h, floor_z=-0.02)
    m0 = dict(specs[0], x=specs[0]["x"] + 0.2, y=specs[0]["y"] - 0.1, z=specs[0]["z"] + 0.05)
    out, d, msg = fms.anchor_course(specs, m0)
    assert out is not None and np.allclose(d, [0.2, -0.1, 0.05]), msg
    assert all(abs(o["x"] - g["x"] - 0.2) < 1e-9 and abs(o["y"] - g["y"] + 0.1) < 1e-9 for o, g in zip(out, specs))
    for bad in (dict(m0, x=specs[0]["x"] + 0.8), dict(m0, z=specs[0]["z"] + 0.5),
                dict(m0, yaw_deg=specs[0]["yaw_deg"] + 20.0)):
        assert fms.anchor_course(specs, bad)[0] is None
    print("  --anchor-camera: course shifted onto the camera's first gate; >0.5 m / >0.3 m / >15 deg refused  OK")


def _frames_for_gate(spec, start, heading_deg, n=60):
    """Camera frames (/latest.json) that see `spec` from a level drone at `start`, heading heading_deg."""
    h = math.radians(heading_deg)
    d = np.array([spec["x"], spec["y"]]) - start[:2]
    fwd = d[0] * math.cos(h) + d[1] * math.sin(h)
    left = -d[0] * math.sin(h) + d[1] * math.cos(h)
    ang = math.radians(spec["yaw_deg"] - heading_deg)
    return _cam_frames(n=n, x=-left, y=-(spec["z"] - start[2]), z=fwd - fms.CAMERA_AHEAD_OF_BODY_M,
                       nx=-math.sin(ang), nz=math.cos(ang), jitter=0.005)


def test_course_relative_anchored_flight_against_fake_px4():
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(COURSE2["gates"], LAB_START, h, floor_z=LAB_START[2] - (LAB_START[2] + 0.02))
    real_g0 = dict(specs[0], x=specs[0]["x"] - 0.2 * math.sin(h), y=specs[0]["y"] + 0.2 * math.cos(h))  # 0.2 m left
    path = _course_file()
    real = fms.fetch_camera_gate
    try:
        frames = iter(_frames_for_gate(real_g0, LAB_START, LAB_HEADING_DEG))
        fms.fetch_camera_gate = lambda url, timeout=3.0: next(frames)
        fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
        extra = ("--yes", "--course-relative", path, "--anchor-camera", "--camera-url", "http://x/latest.json",
                 "--v-max", "0.5", "--a-max", "0.5", "--finish-dist", "1.5", "--max-error", "0.5")
        (rc, out_dir), log = _quiet(_fly, fake, extra=extra)
        assert rc == 0, log[-2000:]
        s = json.load(open(os.path.join(out_dir, "summary.json")))
        g = json.load(open(os.path.join(out_dir, "test_gates.json")))["gates"]
        assert s["gates_passed"] and fake.sub == fms.PX4_SUB_AUTO_LAND, s
        assert abs(g[0]["x"] - real_g0["x"]) < 0.03 and abs(g[0]["y"] - real_g0["y"]) < 0.03, (g[0], real_g0)
        assert "[anchor]" in log and "[course] floor" in log
        far = dict(real_g0, x=real_g0["x"] + 0.9)                       # tape 0.9 m off: refuse
        frames = iter(_frames_for_gate(far, LAB_START, LAB_HEADING_DEG))
        fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
        (rc, _), log = _quiet(_fly, fake, extra=extra)
        assert rc == 2 and "disagree" in log and fake.offboard_commands == 0, log[-1200:]
    finally:
        fms.fetch_camera_gate = real
    print("  --course-relative --anchor-camera on the fake PX4: 2-gate course shifted 0.2 m onto the camera, "
          "both gates passed, landed; 0.9 m disagreement refused before OFFBOARD  OK")


def test_anchor_with_two_gates_in_view():
    """2026-11-30 sim rehearsal: from the start spot gate_1 is in view too. The anchor must lock onto the
    fix nearest the taped gate_0 (it used to take the lowest-reprojection fix and mix the two gates)."""
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(COURSE2["gates"], LAB_START, h, floor_z=-0.02)
    real_g0 = dict(specs[0], x=specs[0]["x"] + 0.15)
    f0 = _frames_for_gate(real_g0, LAB_START, LAB_HEADING_DEG, n=12)
    f1 = _frames_for_gate(specs[1], LAB_START, LAB_HEADING_DEG, n=12)
    mixed = []
    for k, (a, b) in enumerate(zip(f0, f1)):
        d0, d1 = dict(a["detections"][0]), dict(b["detections"][0])
        d0["reproj_px"], d1["reproj_px"] = (2.0, 0.5) if k % 2 else (0.5, 2.0)   # gate_1 "better" half the time
        mixed.append({"age_s": 0.2, "frame": 500 + k, "detections": [d1, d0]})
    m0, msg = fms.gate_from_camera(mixed, LAB_START, h, limits=fms.ANCHOR_LIMITS,
                                   expect=fms.expected_in_camera(specs[0], LAB_START, h))
    assert m0 is not None, msg
    assert abs(m0["x"] - real_g0["x"]) < 0.03 and abs(m0["y"] - real_g0["y"]) < 0.03, (m0, real_g0)
    near, msg = fms.gate_from_camera(mixed, LAB_START, h, limits=fms.ANCHOR_LIMITS)      # no tape: nearest
    assert near is not None and abs(near["x"] - real_g0["x"]) < 0.03, msg
    far = fms.expected_in_camera(dict(specs[0], y=specs[0]["y"] + 3.0), LAB_START, h)     # tape far off (no gate there)
    none, msg = fms.gate_from_camera(mixed, LAB_START, h, limits=fms.ANCHOR_LIMITS, expect=far)
    assert none is None and "where the tape puts it" in msg, msg
    e = fms.expected_in_camera(specs[0], LAB_START, h)
    assert abs(e[2] - (math.hypot(specs[0]["x"] - LAB_START[0], specs[0]["y"] - LAB_START[1]) * math.cos(
        math.atan2(specs[0]["y"] - LAB_START[1], specs[0]["x"] - LAB_START[0]) - h) - fms.CAMERA_AHEAD_OF_BODY_M)) < 1e-9
    print("  two gates in view: anchor locks onto the taped gate_0, no-tape picks the nearest, far tape refuses  OK")


def test_slalom3_lab_plan_only():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "courses", "slalom3_lab.json")
    out = os.path.join(tempfile.mkdtemp(), "plan")
    args = fms.build_parser().parse_args(["--plan-only", "--course-relative", path, "--start", "0", "0", "1.9",
                                          "--heading", "0", "--v-max", "0.4", "--a-max", "0.5",
                                          "--finish-dist", "1.5", "--out-dir", out])
    rc, log = _quiet(fms.run, args)
    assert rc == 0 and "slalom3_lab" in log, log[-1500:]
    print("  courses/slalom3_lab.json: --plan-only plans through all 3 gates  OK")


# --------------------------------------------------------------------------
# In-flight replanning (--replan, px4/course_replan.py)
# --------------------------------------------------------------------------

import course_replan  # noqa: E402

SLALOM70_UP = {"course_name": "slalom70_up", "gates": [
    {"name": "gate_0", "ahead": 3.61, "left": 0.40, "up": 0.0, "yaw_deg": 7.9},
    {"name": "gate_1", "ahead": 6.02, "left": -2.28, "up": 0.0, "yaw_deg": -22.1},
    {"name": "gate_2", "ahead": 9.14, "left": -1.45, "up": 0.165, "yaw_deg": -7.1}]}


def test_camera_fix_to_enu_geometry():
    h = math.radians(LAB_HEADING_DEG)
    spec = {"x": LAB_START[0] + 3.0, "y": LAB_START[1] + 1.0, "z": LAB_START[2] + 0.3, "yaw_deg": 40.0}
    e = fms.expected_in_camera(spec, LAB_START, h)
    det = {"x_m": e[0], "y_m": e[1], "z_m": e[2], "nx": -math.sin(math.radians(40.0) - h), "ny": 0.0,
           "nz": math.cos(math.radians(40.0) - h)}
    c, n, rng = course_replan.camera_fix_to_enu(det, fms.enu_to_ned(LAB_START), 0.0, 0.0, fms.yaw_enu_to_ned(h))
    assert np.allclose(c, [spec["x"], spec["y"], spec["z"]], atol=1e-9), (c, spec)
    assert abs(math.degrees(math.atan2(n[1], n[0])) - 40.0) < 1e-6 and abs(rng - np.linalg.norm(e)) < 1e-12
    # pitched 10 deg nose-down: a point straight ahead of the lens is below and ahead of the drone
    c, _, _ = course_replan.camera_fix_to_enu({"x_m": 0.0, "y_m": 0.0, "z_m": 2.0}, np.zeros(3), 0.0,
                                              math.radians(-10.0), 0.0)
    assert abs(c[2] - (-2.071 * math.sin(math.radians(10.0)))) < 1e-3 and c[1] > 2.0
    print("  camera fix -> PX4 frame: inverse of the anchor's geometry (level), and tilt applied  OK")


def _sim_camera(fake, true_specs, fov_deg=45.0, max_range=6.0):
    """/latest.json from the drone's TRUE pose: corner fixes of every true gate in view."""
    state = {"frame": 0}

    def fetch(url, timeout=3.0):
        state["frame"] += 1
        pos = fms.ned_to_enu(fake.pos)
        h = fms.yaw_ned_to_enu(fake.yaw)
        dets = []
        for g in true_specs:
            e = fms.expected_in_camera(g, pos, h)
            if e[2] < 0.5 or np.linalg.norm(e) > max_range or abs(math.degrees(math.atan2(e[0], e[2]))) > fov_deg:
                continue
            a = math.radians(g["yaw_deg"]) - h
            dets.append({"src": "yolo+color", "range_m": float(np.linalg.norm(e)), "x_m": float(e[0]),
                         "y_m": float(e[1]), "z_m": float(e[2]), "nx": -math.sin(a), "ny": 0.0,
                         "nz": math.cos(a), "reproj_px": 1.0})
        return {"age_s": 0.05, "frame": state["frame"], "detections": dets}
    return fetch


def _true_crossings(truth_log, specs):
    """[(gate, lateral offset m, inside the opening)] where the TRUE path crosses each gate's plane."""
    t = np.array([a for a, _ in truth_log])
    p = np.array([b for _, b in truth_log])
    out = []
    for g in specs:
        c = np.array([g["x"], g["y"], g["z"]])
        yaw = math.radians(g["yaw_deg"])
        n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        s_ = (p - c) @ n
        k = np.where((s_[:-1] < 0) & (s_[1:] >= 0))[0]
        if not len(k):
            out.append((g["name"], None, False))
            continue
        i = k[0]
        f = -s_[i] / (s_[i + 1] - s_[i])
        q = p[i] + f * (p[i + 1] - p[i])
        lat = float(np.linalg.norm((q - c) - ((q - c) @ n) * n))
        out.append((g["name"], lat, lat < g.get("side", 0.8636) / 2))
    return out


def _true_speeds(truth_log, specs):
    """True speed (m/s) where the TRUE path crosses each gate's plane (None if it never does)."""
    t = np.array([a for a, _ in truth_log])
    p = np.array([b for _, b in truth_log])
    v = np.gradient(p, t, axis=0)
    out = []
    for g in specs:
        c = np.array([g["x"], g["y"], g["z"]])
        yaw = math.radians(g["yaw_deg"])
        s_ = (p - c) @ np.array([math.cos(yaw), math.sin(yaw), 0.0])
        k = np.where((s_[:-1] < 0) & (s_[1:] >= 0))[0]
        out.append(float(np.linalg.norm(v[k[0]])) if len(k) else None)
    return out


def _fly_drifting(replan, drift_enu):
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    fake.drift_rate = np.asarray(drift_enu, dtype=float)
    path = _course_file(SLALOM70_UP)
    specs = fms.relative_course_specs(SLALOM70_UP["gates"], LAB_START, math.radians(LAB_HEADING_DEG))
    real = fms.fetch_camera_gate
    try:
        fms.fetch_camera_gate = _sim_camera(fake, specs)
        extra = ["--yes", "--course-relative", path, "--yaw-mode", "next_gate", "--v-max", "0.4", "--a-max", "0.5",
                 "--finish-dist", "1.5", "--max-error", "0.7", "--camera-url", "http://x/latest.json"]
        if replan:
            extra += ["--replan", "--replan-sync"]                  # deterministic on the fake clock
        (rc, out_dir), log = _quiet(_fly, fake, extra=tuple(extra))
    finally:
        fms.fetch_camera_gate = real
    return rc, out_dir, log, fake, specs


def test_replan_corrects_drift_against_fake_px4():
    """The estimate drifts 0.01 m/s sideways (about 0.5 m by gate_2, like the 70% slalom's flow drift in
    Isaac, 2026-11-30). Flown as planned, the TRUE path misses gate_2; with --replan the camera's view of the
    true gates pulls the plan back and every gate is passed near its center."""
    drift = [-0.01 * math.sin(math.radians(LAB_HEADING_DEG)), 0.01 * math.cos(math.radians(LAB_HEADING_DEG)), 0.0]
    rc0, _, log0, fake0, specs = _fly_drifting(False, drift)
    blind = _true_crossings(fake0.truth_log, specs)
    rc1, out1, log1, fake1, _ = _fly_drifting(True, drift)
    fixed = _true_crossings(fake1.truth_log, specs)
    s = json.load(open(os.path.join(out1, "summary.json")))
    assert rc1 == 0, log1[-2500:]
    assert not all(inside for _, _, inside in blind), blind            # blind: at least one gate missed
    assert all(inside and lat < 0.2 for _, lat, inside in fixed), fixed
    # Replans must not slow the course down (Isaac 2026-12-01: 0.09-0.18 m/s through the gates at v_max 0.4,
    # fixed in min_snap.fit_to_limits): through every gate at >= 0.25 m/s
    speeds = _true_speeds(fake1.truth_log, specs)
    assert all(v is not None and v >= 0.25 for v in speeds), speeds
    assert len(s["replan"]["plans"]) >= 3 and s["replan"]["fixes_used"] > 20, s["replan"]
    assert fake1.sub == fms.PX4_SUB_AUTO_LAND
    print("  0.01 m/s estimate drift: blind run true offsets " +
          ", ".join(f"{n} {lat:.2f} m{'' if ok else ' MISSED'}" for n, lat, ok in blind if lat is not None) +
          "; --replan " + ", ".join(f"{n} {lat:.2f} m" for n, lat, _ in fixed) +
          f" ({len(s['replan']['plans']) - 1} replans, through the gates at "
          + "/".join(f"{v:.2f}" for v in speeds) + " m/s, landed)  OK")


def test_replan_threaded_mode_runs():
    """The default background-thread replanning, at REAL-TIME pace (the fake PX4's clock also sleeps for
    real, so a replan takes the time it takes): one gate 2.6 m ahead with a 0.02 m/s drift. The replans
    start lead_s ahead and are switched to at their start, so the flight completes without a setpoint jump,
    passes the gate and stops its thread."""
    import threading
    import time as _time
    course = {"course_name": "one", "gates": [{"name": "gate_0", "ahead": 2.6, "left": 0.0, "up": 0.0}]}
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    fake.drift_rate = np.array([0.0, 0.02, 0.0])
    fake_sleep = fake.sleep
    fake.sleep = lambda dt: (fake_sleep(dt), _time.sleep(max(float(dt), 0.0)))
    specs = fms.relative_course_specs(course["gates"], LAB_START, math.radians(LAB_HEADING_DEG))
    real = fms.fetch_camera_gate
    try:
        fms.fetch_camera_gate = _sim_camera(fake, specs)
        (rc, out_dir), log = _quiet(_fly, fake, extra=("--yes", "--course-relative", _course_file(course), "--replan",
                                                       "--v-max", "0.5", "--a-max", "0.5", "--finish-dist", "1.0",
                                                       "--hover-s", "0.5", "--camera-url", "http://x/latest.json"))
    finally:
        fms.fetch_camera_gate = real
    s = json.load(open(os.path.join(out_dir, "summary.json")))
    r = s["replan"]
    crossed = _true_crossings(fake.truth_log, specs)
    assert rc == 0 and r["worker_error"] is None and r["fixes_used"] > 0, (rc, s["status"], r)
    assert crossed[0][2], crossed
    assert not any(th.name == "replan" and th.is_alive() for th in threading.enumerate())
    print(f"  --replan in its background thread, real-time pace: gate passed {crossed[0][1]:.2f} m off center, "
          f"{len(r['plans']) - 1} replan(s) ({r['replans_late']} late), lead {r['final_lead_s']} s, thread stopped  OK")


def test_find_autopilot_ignores_other_senders():
    """Isaac 2026-12-01: the first heartbeat came from the flow injector; the link locked onto it and ignored
    PX4. find_autopilot must wait for PX4's own heartbeat and address that system."""
    class Master:
        def __init__(self, msgs):
            self.msgs = list(msgs)
            self.target_system = self.target_component = 0

        def recv_match(self, type=None, blocking=False, timeout=None):
            return self.msgs.pop(0) if self.msgs else None

    def hb(sysid, compid, autopilot):
        m = _Msg("HEARTBEAT", autopilot=autopilot, base_mode=0, custom_mode=0)
        m.get_srcSystem = lambda: sysid
        m.get_srcComponent = lambda: compid
        return m
    m = Master([hb(42, 197, 8), hb(255, 190, 8), hb(1, 1, fms.MAV_AUTOPILOT_PX4)])
    lines = []
    clock = iter(range(1000)).__next__
    assert fms.find_autopilot(m, timeout=50, clock=clock, out=lines.append) == 1
    assert m.target_system == 1 and m.target_component == 1 and "ignored heartbeats" in lines[0]
    m = Master([hb(42, 197, 8)] * 3)
    assert fms.find_autopilot(m, timeout=5, clock=iter(range(1000)).__next__, out=lines.append) is None
    print("  find_autopilot: skips the injector's and a GCS's heartbeats, addresses PX4's; none -> refuses  OK")


def test_replan_caps_and_off_course_fixes():
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(SLALOM70_UP["gates"], LAB_START, h)
    cr = course_replan.CourseReplanner(specs, LAB_START, h, 0.4, 0.5, cap_m=0.5)
    pose = (fms.enu_to_ned(LAB_START), 0.0, 0.0, fms.yaw_enu_to_ned(h))
    far_off = dict(specs[0], x=specs[0]["x"] + 0.9 * math.sin(h), y=specs[0]["y"] - 0.9 * math.cos(h))
    e = fms.expected_in_camera(far_off, LAB_START, h)
    cr.add_fixes(0.0, {"detections": [{"src": "yolo+color", "x_m": e[0], "y_m": e[1], "z_m": e[2]}]}, pose)
    assert cr.n_off_course == 1 and cr.n_used == 0
    near = dict(specs[0], x=specs[0]["x"] + 0.48 * math.sin(h), y=specs[0]["y"] - 0.48 * math.cos(h))
    e = fms.expected_in_camera(near, LAB_START, h)
    for k in range(40):                                   # many sightings just inside the cap
        cr.add_fixes(0.1 * k, {"detections": [{"src": "yolo+color", "x_m": e[0], "y_m": e[1], "z_m": e[2]}]}, pose)
    shift = np.linalg.norm(cr.gate_offsets()[0][1])
    assert cr.n_used == 40 and 0.4 < shift <= 0.5 + 1e-9, (cr.n_used, shift)
    cr.map.gates[0].center = cr.prior[0].center + np.array([0.0, 0.9, 0.0])   # however the map got there,
    cr._clamp()                                                                # a gate is clamped to the cap
    assert abs(np.linalg.norm(cr.gate_offsets()[0][1]) - 0.5) < 1e-9
    print(f"  --replan limits: a fix 0.9 m off the tape is ignored; a gate never moves more than 0.5 m "
          f"(fixes at 0.48 m -> {shift:.2f} m; a 0.9 m map error clamped to 0.50 m)  OK")


def test_replan_commit_zone_checked_at_plan_start():
    """Real drone 2026-12-05 (slalom70_09): replans took 0.6-1.1 s on the VOXL 2 with the camera running, so
    the threaded follower planned 1.3-1.7 s ahead. A replan asked for 1.8 m before gate_0 (just outside the
    commit zone) started 1.2 m before it, the new plan nearly stopped in front of the gate, and the drone
    crept through off center and clipped the post. The commit zone must hold where the new plan STARTS."""
    h = math.radians(LAB_HEADING_DEG)
    specs = fms.relative_course_specs(SLALOM70_UP["gates"], LAB_START, h)
    cr = course_replan.CourseReplanner(specs, LAB_START, h, 0.4, 0.5)
    _quiet(cr.first_plan, 0.0, LAB_START)
    rp, g = cr.replanner, cr.prior[0]
    before = lambda p: float((g.center - p) @ g.normal)        # m before gate_0's plane
    ref = lambda t: rp._start_state(t)[0]
    ts = np.arange(0.0, 30.0, 0.02)
    t_in = next(t for t in ts if before(ref(t)) < 1.2)        # the plan would start 1.2 m out (run 09)
    t_far = next(t for t in ts if before(ref(t)) < 2.6)
    lead = t_in - next(t for t in ts if before(ref(t)) < 1.9)   # asked for 1.9 m out (~1.7 s ahead at 0.4 m/s)
    est_in = ref(t_in - lead)                                  # the drone when that replan is asked for
    assert before(est_in) > cr.replanner.commit_dist, before(est_in)   # outside the zone at the drone...
    cr.map.gates[0].center = g.center + 0.1 * np.cross([0, 0, 1.0], g.normal)   # gate_0 moved 0.1 m sideways
    n = len(rp.plans)
    _quiet(cr.update, t_in, est_in)
    assert len(rp.plans) == n, [p.reason for p in rp.plans]    # ...but the plan would start inside: no replan
    _quiet(cr.update, t_far, ref(t_far - lead))
    assert len(rp.plans) == n + 1 and "gate_0 moved" in rp.plans[-1].reason, [p.reason for p in rp.plans]
    print(f"  commit zone at the plan's start: asked {before(est_in):.2f} m out with a {lead:.1f} s lead (start "
          f"{before(ref(t_in)):.2f} m out) -> no replan; asked {before(ref(t_far - lead)):.2f} m out (start "
          f"{before(ref(t_far)):.2f} m) -> replanned  OK")


def test_gate_ahead_refuses_reposition():
    fake = FakePX4(start_enu=LAB_START, heading_enu_deg=LAB_HEADING_DEG)
    (rc, _), log = _quiet(_fly, fake, extra=(*SINGLE, "--reposition"))
    assert rc == 2 and "REFUSING" in log and fake.offboard_commands == 0
    print("  --gate-ahead with --reposition refuses  OK")


def test_gate_ahead_plan_only():
    tmp = tempfile.mkdtemp()
    args = _args(tmp, ["--plan-only", "--gate-ahead", "3", "--start", "0", "0", "1.5", "--heading", "0",
                       "--v-max", "1", "--a-max", "1", "--finish-dist", "2"])
    rc, _ = _quiet(fms.run, args)
    assert rc == 0 and os.path.exists(os.path.join(args.out_dir, "plan_reference.csv"))
    print("  --plan-only --gate-ahead writes the one-gate plan  OK")


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\nAll tests passed. ({len(tests)})")
