# Fully autonomous 3-gate slalom: `slalom3_lab_70`

The Isaac 3-gate slalom (`rl/tracks/slalom3_pink36.json`) at **70% of its distances**, same gate turns,
gate centers at 1.9 m (gate_2 at 2.065 m, 6.5 in higher). One command takes off, flies the three gates and lands
(`px4/fly_course_autonomous.sh`). Floor layout: `slalom3_lab_70_layout.png`.

Planned (offline, `--plan-only`): 51 s at 0.4 m/s, peak acceleration 0.17 m/s², every gate crossed
dead center and square (0.43 m to the frame). Gate passes at about 16 s, 32 s and 44 s into the course.
In Isaac on 2026-11-30, the same layout at full size passed all three gates both on sim GPS (1–3 cm off
center) and on an optical-flow + rangefinder estimator like the drone's (about 12.5 cm off center).

**Not yet done:** the course is flown blind between gates. The camera only anchors the start, on gate 0.
Optical-flow drift during the ~50 s course (0.5 m jumps and about 1 m over minutes were seen on 11-28)
eats into the 0.43 m margin. First runs are a test of exactly that. Fly slowly, kill switch ready.

## 1. Before the session

- **Drone settings.** Read these back, and set `MPC_THR_HOVER` 0.14 first (approved 2026-11-30, not yet
  applied: at 0.13 the drone sank back toward the floor after takeoff):
  ```
  for p in EKF2_HGT_REF EKF2_RNG_CTRL EKF2_GND_EFF_DZ EKF2_ACC_NOISE EKF2_ACC_B_NOISE EKF2_BARO_NOISE MPC_Z_VEL_MAX_UP MPC_THR_HOVER COM_FLTMODE1 COM_OBL_RC_ACT NAV_RCL_ACT; do px4-param show $p | grep -F "$p "; done
  ```
  Expected values, in order: 2, 2, 0, 0.7, 0.01, 1.0, 0.1, **0.14**, 8, 4, 3.
- **Hardware:** new or checked props, motor screws, VOXL 2 mounting. Vibration has been high (about 1.4 in
  flight), and PX4 logged "High Accelerometer Bias" on 11-28.
- **Kill switch test,** props off: arm, flip channel 5, motors stop, QGC shows disarmed.

## 2. The floor (all distances from the START spot, along / square to the heading line)

Clear area: from 1 m behind the start to 11.6 m ahead, and from 3.7 m right to 1.5 m left of the heading
line. Plain, textured floor under the whole path, with no boxes or cables: the rangefinder is PX4's
height source, so anything under the drone looks like the floor rising.

1. **Tape the start spot and a straight heading line** at least 3 m long. **The heading matters most:** a
   2° error moves gate 2 about 0.3 m, and the camera anchoring can't correct a heading error.
2. **Gates.** Mark the center, and the two frame edges, on the floor. Then stand each gate so its frame is
   directly above its two edge marks (plumb line), with the center at **1.90 m for gate_0 and gate_1,
   2.065 m for gate_2** (6.5 in higher).

| Gate | Center: ahead / left (m) | Center height | Frame left edge: ahead / left | Frame right edge: ahead / left | Turned |
|---|---|---|---|---|---|
| gate_0 | 3.61 / +0.40 | 1.90 m | 3.55 / +0.85 | 3.67 / −0.05 | +7.9° (left) |
| gate_1 | 6.02 / −2.28 | 1.90 m | 6.19 / −1.86 | 5.85 / −2.70 | −22.1° (right) |
| gate_2 | 9.14 / −1.45 | **2.065 m** | 9.20 / −1.00 | 9.08 / −1.90 | −7.1° (right) |

"Left" is negative to the right. "Left edge" and "right edge" are as seen flying through the gate.

3. **If you can't place a gate exactly there, measure where it actually is and edit
   `px4/courses/slalom3_lab_70.json` to match.** Then re-check the plan, without the drone:
   ```
   python3 px4/fly_min_snap_offboard.py --plan-only --course-relative px4/courses/slalom3_lab_70.json --start 0 0 1.9 --heading 0 --v-max 0.4 --a-max 0.5 --finish-dist 1.5 --yaw-mode next_gate --out-dir px4_runs/slalom70_plan
   ```
   Every gate line must say `offset=(+0.00, +0.00)` and a frame margin of about 0.43 m.

## 3. Power up and connect

1. Set the drone **on the start spot, nose along the heading line**. Battery in, so PX4 boots there.
2. Wait about 15 minutes (board warm-up). Transmitter on, mode switch on **Position**, throttle **centered**.
3. Laptop on the drone's hotspot `VOXL-00:c0:ca:b3:a8:d7`. Open three terminals, and in each one run
   `ssh root@192.168.8.1`.

**Terminal 1: MAVLink splitter**
```
nohup python3 /data/repo/vision/mavlink_tee.py > /data/mavlink_tee.log 2>&1 &
```
**Terminal 2: camera, overlay and recording** (new `--out-dir` every run)
```
cd /data/repo/docker/voxl2-tflite-gpu
./run.sh env PYTHONPATH=/repo/.pylibs python3 vision/live_gate_test.py --detector hybrid --model vision/yolo_gate/weights/pink_det_v1_480x640_float16.tflite --delegate gpu --url http://localhost/video_raw/hires_front_small_color --gate-side 0.8636 --calib vision/calib/hires_front_1024x768.yml --duration 0 --serve-port 8091 --mavlink udpin:127.0.0.1:14602 --out-dir vision/live_runs/slalom70_cam_01
```
Open `http://192.168.8.1:8091/`. **gate_0 must show a green corner fix from the start spot.**

## 4. Fly (Terminal 3): one command
```
cd /data/repo/docker/voxl2-tflite-gpu
./run.sh bash px4/fly_course_autonomous.sh px4/courses/slalom3_lab_70.json slalom70_01
```
To change a setting, pass it through `env`, for example a slower first run:
`./run.sh env V_MAX=0.3 bash px4/fly_course_autonomous.sh px4/courses/slalom3_lab_70.json slalom70_01`.
The run name must be new each time; the script refuses to overwrite.

**What happens (about 2 minutes):**
1. **Preflight, then "Take off?".** Answer `y`. This is the only question.
2. **Climb** 1.8 m at 0.1 m/s (about 34 s), hover 3 s, hand over to Position mode.
3. **Course script:**
   - in-air preflight;
   - the floor height from the rangefinder;
   - the camera measures gate_0 and prints `[anchor] camera moves gate_0 by …`;
   - it **refuses if the tape and the camera disagree by more than 0.5 m sideways or 0.3 m in height,** and
     the drone stays hovering in Position mode for the pilot to land.
4. **Fly:** hover 3 s, the course (about 50 s, turning toward the next gate), hold 3 s at the end, then
   **land by itself** about 1.5 m past gate_2, at about (10.6 ahead, 1.6 right).

## 5. Pilot rules (the whole flight)
- Throttle centered, thumbs on the sticks, a finger on the **kill switch**.
- **Kill if:**
  - it climbs by itself during takeoff (PX4's height not following the drone),
  - it heads for a gate frame,
  - it leaves the cleared area.
- **Stabilized (switch up) if:** any `PILOT:` alarm prints, or anything else looks wrong.
- Moving the sticks takes over from Position mode. **Don't catch it by hand:** a hand under the rangefinder
  makes PX4 think the floor rose, and it climbs. Let it land, or kill it and then catch it.

## 6. After
Press Ctrl-C in Terminal 2 (this writes the overlay video). Then pull the logs: `/data/repo/px4_runs/slalom70_01*`,
`vision/live_runs/slalom70_cam_01`, and PX4's log under `/data/px4/log/`.
`flight_logs/2026-11-28/make_flight_videos.py` makes the labeled video.
