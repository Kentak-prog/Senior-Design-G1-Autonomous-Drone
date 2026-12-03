# Isaac: 70% lab slalom, in-flight replanning and camera anchoring (2026-12-01/02)

Course: `px4/courses/slalom3_lab_70.json`.
- The 3-gate slalom at 70% of its distances: pink 0.864 m gates, centers at 1.90 m, gate_2 at 2.065 m.
- Spawned at the true lab gate size.

Drone: the Starling 2 Max C29 model on PX4 SITL with a **drone-like estimator**.
- No GPS: MTF-02P-style optical flow and a rangefinder, injected from Isaac's ground truth, with the drone's
  11-28 EKF2 settings.
- Takeoff needed `MPC_TKO_RAMP_T` 0.1 and `MPC_THR_HOVER` 0.16 for this sim model.

Flown with `px4/fly_min_snap_offboard.py --course-relative ... --anchor-camera --yaw-mode next_gate --v-max 0.4
--a-max 0.5 --finish-dist 1.5`, with or without `--replan`. The camera chain is the sim camera →
`vision/live_gate_test.py` (colour detector) → `/latest.json`.

**Scored against Isaac's ground truth.** Margin is the gap to the frame's inner edge (0.43 m at most, under
0.025 m = a hit). Speed is the true crossing speed.

## 2026-12-01 (commit d8b011a: first `--replan`)

| Run | Test | gate_0 margin | gate_1 margin | gate_2 margin | Verdict |
|---|---|---|---|---|---|
| a | blind (anchor only), natural drift | 0.344 m | 0.273 m | **0.069 m** | Pass, but close at gate_2 |
| b | `--replan`, natural drift | 0.363 m | 0.303 m | 0.367 m | Pass |
| c-blind | blind, + 0.005 rad/s flow bias | 0.122 m | **0.009 m, HIT** | 0.030 m | **Frame hit.** The script's own report said a clean pass: it cannot see drift. |
| c-replan | `--replan`, + 0.005 rad/s flow bias | 0.416 m | 0.398 m | 0.352 m | Pass |

- Replans took 33–36 ms median and 82 ms max in the pod; the first plan took 3.6–4.7 s.
- The runs found three issues, fixed in `98e7a33`:
  - the link took the first heartbeat it heard (the injector's),
  - the report scored against the taped gates,
  - replanned paths slowed down at the gates.

## 2026-12-02

| Run | Commit | Test | gate_0 margin, speed | gate_1 margin, speed | gate_2 margin, speed | Replans (count, median / max ms, first plan) | Verdict |
|---|---|---|---|---|---|---|---|
| b2 | 98e7a33 | `--replan`, natural drift | 0.345 m, 0.43 m/s | 0.397 m, **0.12 m/s** | 0.402 m, 0.39 m/s | 12, 69 / 148 ms, 3.5 s | Pass. The plan nearly stopped at gate_1. |
| c2 | 98e7a33 | `--replan`, + 0.005 rad/s flow bias | 0.344 m, **0.13 m/s** | 0.386 m, 0.41 m/s | 0.219 m, 0.20 m/s | 12, 79 / 222 ms, 4.6 s | Pass, but slow at gate_0 and gate_2 |
| b3 | 9a25997 | `--replan`, natural drift | 0.419 m, 0.23 m/s | 0.405 m, 0.39 m/s | 0.326 m, 0.40 m/s | 8, 104 / 166 ms, 3.1 s | Pass. **gate_1 fixed** (replans now stop 1.8 m before a gate); gate_0 still slower. |
| tape 0.3 m off | 9a25997 | blind, tape 0.3 m left of the gates | 0.402 m, 0.40 m/s | 0.394 m, 0.45 m/s | 0.299 m, 0.34 m/s | – | Pass. The anchor shifted the course 0.24 m onto the gates. |
| tape 0.8 m off | 9a25997 | blind, tape 0.8 m left | – | – | – | – | **Correct refusal** before OFFBOARD: the anchor shift was 0.72 m, over the 0.5 m limit. |
| heading, blind | 9a25997 | start yaw +2.5° | – | – | – | – | **Not flown.** PX4 dropped out of OFFBOARD at once (offboard signal lost) into Position mode; cause still unknown. |
| heading, `--replan` | 9a25997 | start yaw +2.5° | – | – | – | – | **Not run.** PX4 was still armed after the failed blind run. |

**Notes:**
- No replan ran late in any run.
- The heartbeat fix (`find_autopilot`) works without the sim's old workaround.
- The new report scores against the camera-corrected gates and prints the drift warning.
- An earlier 0.8 m-off attempt is invalid: the sim's reset teleport didn't hold. The reset now checks the
  drone's true position.
- The takeoff tests (`EKF2_MIN_RNG` 0.03, hover thrust matched to the model) were skipped and are still open.

## Conclusions so far
- **Blind flying is drift-limited.** Natural drift left 0.07 m at gate_2, and a little more drift hit
  gate_1 while the script reported a pass.
- **`--replan` keeps every gate at 0.22–0.42 m margin,** with or without the extra drift.
- **Camera anchoring corrects a 0.3 m taping error and refuses a 0.8 m one.**
- **Still open:**
  - gate_0 crossing speed with `--replan` (0.13–0.23 m/s),
  - the heading-error test (the OFFBOARD drop to investigate first),
  - the takeoff tests.

Raw results are in the pod under `/workspace/claude_scratch/runs/`: for each run, `summary.json`,
`<run>_takeoff/`, `<run>_truth.csv` and `<run>.log`. The camera recordings are too large for the repo.

## 2026-12-02, later (all on 9a25997)

### The OFFBOARD drop in the first heading run: a sim-speed artifact
The script waits about 4 s of wall time for PX4's heartbeat to confirm OFFBOARD (1.5 s pre-stream plus
5 × 0.5 s). At the sim's 0.12× speed, PX4's heartbeat arrives only every 6–8 s of wall time. The sim now
runs PX4's onboard heartbeat at 20 Hz. On the drone the timing is fine.

### Heading error, start yaw +2.5°

| Run | gate_0 margin / speed | gate_1 margin / speed | gate_2 margin / speed | Replans | Verdict |
|---|---|---|---|---|---|
| blind | 0.327 m / 0.40 m/s | 0.379 m / 0.45 m/s | 0.365 m / 0.35 m/s | – | Pass |
| `--replan` | 0.398 m / 0.31 m/s | 0.309 m / 0.37 m/s | 0.380 m / 0.40 m/s | 9 (75 / 118 ms) | Pass |

**This does not isolate a 2.5° error:**
- PX4's own heading at the start varies by 1–3° from run to run in this sim: +3.3° in the blind run,
  +1.2° in the replan run, and +2.4° in b3 with no yaw set at all.
- In the blind run, the expected ~0.25 m leftward error at gate_2 is roughly cancelled by the usual
  rightward flow drift.

To isolate it, set the start so that PX4's heading reads exactly 2.5° off.

### gate_0 slowdown with `--replan`: in the plan, not the drone
- c2's 0.13 m/s was the pre-9a25997 mechanism (a replan at the old commit distance).
- b3's 0.23 m/s reproduces offline as a mild planned dip (0.40 → 0.25–0.30 m/s) after a replan just
  outside the 1.8 m cutoff.
- A planner change to remove it made replans slower overall, so it was reverted.
- Not a safety issue; revisit when going for speed.

### Takeoff (`takeoff_hover`, 1.8 m at 0.1 m/s, `MPC_TKO_RAMP_T` 0.1)

| Test | `EKF2_MIN_RNG` | `MPC_THR_HOVER` | Lifted | Rangefinder fused after PX4 calls it airborne | Result |
|---|---|---|---|---|---|
| T0 | 0.05 | 0.16 | yes | **no, for about 3 s** (until the reading reached ~0.07 m) | Completed. Rose to 0.21 m, sank back to 0.10 m, then climbed. |
| T1 | 0.03 | 0.16 | yes | **yes**, apart from ~1.5 s at liftoff | Completed. Hover error 0.029 m mean; settled back 0.25 → 0.16 m. |
| T2 | 0.03 | 0.14 (model 0.139) | **no** | no: still sitting at 0.03–0.05 m, rejected by PX4's stuck-sensor check | The height estimate drifted up 0.44 m and thrust fell to 0.12; aborted and landed. |

**Takeaways for the drone:**
- `EKF2_MIN_RNG` 0.03 keeps the rangefinder fused through liftoff.
- `MPC_THR_HOVER` must sit slightly ABOVE the true hover thrust; at exactly the true hover the drone never
  lifts. The drone's own hover-thrust estimate was 0.141–0.148, which argues for about 0.15 rather than
  the 0.14 approved on 11-30.
- The sim does not reproduce the real drone's wrong-way vz at spool-up: PX4's estimated vz always had the
  right sign here.

Raw results in the pod, under `/workspace/claude_scratch/runs/`:
- `run_hdg25b_blind*`, `run_hdg25b_replan*`
- `tko_T0_minrng005`, `tko_T1_minrng003`, `tko_T2_minrng003_hov014`
