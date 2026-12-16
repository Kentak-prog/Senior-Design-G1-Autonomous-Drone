# Senior-Design-G1-Autonomous-Drone

Autonomous Racing Drone: From Simulation to Deployment. Senior design (Engineering Design 2), Group 1, 2026.

| Real drone, onboard camera | Isaac Sim, chase camera |
|:---:|:---:|
| <img src="graphics/gifs/2026-11-28_one-gate_real-drone_onboard-gate-pass.gif" width="100%" alt="The real Starling 2 Max flying itself through a gate, seen from its own front camera"> | <img src="graphics/gifs/2026-12-09_speed-oval7_swift-vio_v12a12_3-laps_chase-cam.gif" width="100%" alt="The simulated Starling racing three laps of a seven-gate oval in Isaac Sim"> |
| The Starling 2 Max flies itself through a gate (2026-11-28) | Three laps of a 7-gate oval at up to 12 m/s on VIO + gate drift filter, no GPS (2.5x speed) |

**Jump to:** [Directory of programs](#directory-of-programs) · [About this repository](#about-this-repository) ·
[How it works, in pictures](#how-it-works-in-pictures) · [Running our repo in Isaac Sim](#running-our-repo-in-isaac-sim) ·
[Following along or forking](#following-along-or-forking)

## Directory of programs

Entry points (the programs you run) are in **bold**. Every folder also has `test_*.py` files: run each with
`python3 <file>`, and it ends with `All tests passed`.

### `workspace/`: Isaac Sim scripts (run in Isaac's Script Editor)

| Program | What it does |
|---|---|
| **`spawn_starling.py`** | Spawns the Starling 2 Max (C29) with our measured dynamics and its front camera, adds a ground plane if needed, and sets PX4 SITL's parameters automatically. Open it and press Run. |
| **`spawn_example.py`** | Spawns Pegasus' Iris quadrotor, our first sim drone, with the same PX4 / ROS 2 setup |
| **`sim_clock.py`** | Puts every ROS 2 topic from Isaac on one simulation clock |
| **`spawn_gates_from_manifest.py`** | Spawns a saved gate course (JSON manifest) at fixed world poses |
| `spawn_test_gates.py` | Spawns magenta test gates relative to the camera, for vision accuracy tests |
| `spawn_track.py` | Spawns a whole race track from `rl/tracks/*.json` |
| `reset_drone.py` | Puts the drone back upright at the takeoff spot after a crash, without restarting Isaac |
| `build_starling_usd.py` | Builds the Starling USD model (`assets/starling2max_c29.usd`) from the SolidWorks meshes |
| `STARLING2MAX_DYNAMICS.md` | Where every number in the drone model comes from |

### `vision/`: gate perception

| Program | What it does |
|---|---|
| `gate_pose.py` | Four gate-corner pixels → 6-DOF gate pose (SQPnP) |
| `color_gate_detector.py` | Color-based gate detector, used in simulation and as part of the hybrid detector |
| `camera.py` | Pinhole camera model and frame conventions |
| **`live_gate_test.py`** | Real drone: camera feed → detector → pose, with an overlay video and a per-frame CSV |
| `mavlink_tee.py` | On the VOXL 2: lets several programs share PX4's MAVLink link |
| `yolo_gate/` | YOLO11n gate detector: dataset tools, TFLite export, `tflite_gpu.py` (runs it on the VOXL 2 GPU), `bench_yolo.py` |
| `calib/` | Camera calibration (`calibrate_hires.py`) and the `hires_front` calibration file |
| `gate_cnn/` | Earlier gate-corner CNN written in NumPy, compared against the color detector |
| `gate_error_eval/` | Gate-pose error vs ground truth: record, evaluate (`eval_gate_bag.py`), plot |
| `eval_isaac_gates.py`, `verify_isaac_pipeline.py` | Check the vision pipeline against a live Isaac Sim |

### `Trajectory/`: path planning

| Program | What it does |
|---|---|
| `min_snap.py`, `min_snap_planner.py` | Minimum-snap trajectory through the gates |
| `gate_path.py` | Gate poses → waypoints → min-snap trajectory |
| `trajectory_reference.py` | Min-snap trajectory → the 12-state reference the MPC tracks |
| `gate_map.py`, `replanner.py`, `replan_session.py` | Gate map refined by the camera, and in-flight replanning over one or more laps |
| `AStar3DPlanner.py` | A* path planner in 3D |
| **`simulate_vio_mpc.py`** | Offline rehearsal: the MPC flies the course on VIO only (IMU + camera) |
| `simulate_min_snap.py`, `simulate_replanning.py` | Offline tests of planning and replanning |
| `make_circle_course.py`, `check_course_camera.py` | Make a course; check that the camera sees a gate along the whole lap |
| `isaac_results/` | Results of the Isaac Sim flights |

### `control/`: model predictive control and state estimation

| Program | What it does |
|---|---|
| `mpc_core.py` | NMPC that tracks the min-snap reference (no ROS) |
| `MPC_Optimizer.py`, `MPC_Cost_Function.py`, `Runge_Kutta_4_Discretizer.py`, `drone_constraints.py` | The NMPC itself: CasADi optimizer, cost, RK4 model, limits |
| `Drone_State_Equations.py`, `New_Drone_State_Equations.py` | 12-state quadrotor equations of motion |
| `Kalman_Filter_MPC.py` | 12-state EKF for the MPC |
| `vio.py` | Gate-based visual-inertial odometry on a known gate map |
| `drift_filter.py` | Swift-style filter that corrects VIO drift using the gates |
| `vehicles.py` | Vehicle profiles (Iris, Starling 2, Starling 2 Max): every airframe number in one place |
| `px4_attitude_plant.py` | PX4-like plant for rehearsing the MPC offline |
| `Drone_Race_Simulation.py` | Closed-loop racing simulation |

### `rl/`: reinforcement learning and controller comparison

| Program | What it does |
|---|---|
| **`train.py`** | PPO training of the racing policy (Stable-Baselines3) |
| `race_env.py`, `quad_sim.py` | Batched racing environment and quadrotor simulator for training |
| `pid_controller.py`, `mpc_controller.py`, `rl_policy.py` | PID baseline, NMPC and RL policy, all behind the same controller interface |
| **`compare.py`** | Three-way comparison: PID vs NMPC vs RL |
| `fly_course.py`, `course.py`, `drone_params.py` | Fly one controller on a course; course geometry; drone parameters |
| `isaac/` | Flies these controllers in Isaac Sim through PX4 (`runner.py`), the thrust + body-rate MPCs (`mpc_ctbr.py`, `mpc_rate.py`, `mpc_rate_acados.py`), calibration and results (`RESULTS_*.md`) |

### `ros2_nodes/`: the ROS 2 flight stack in simulation

| Program | What it does |
|---|---|
| `vio_node.py` / `swift_vio_node.py` | IMU + camera → pose estimate (gate VIO / Swift-style drift filter) |
| `min_snap_node.py` / `replan_node.py` | Gates + pose → min-snap reference (fixed plan / replans in flight) |
| `mpc_node.py` | NMPC → attitude + thrust setpoint, 50 Hz |
| `mpc_offboard_bridge.py` | Setpoints → PX4 OFFBOARD over MAVLink, with aborts |
| `flight_monitor.py` | Preflight GO / NO-GO, flight log, watchdog |
| `ros_camera_pose_fallback.py`, `ros_state.py` | Camera → gate poses; ROS messages → 12-state |

`README.md` in this folder shows the topic graph. The message types are in `drone_msgs/`.

### `px4/`: PX4 flights, real drone and SITL

| Program | What it does |
|---|---|
| **`fly_course_autonomous.sh`** | Real drone: takes off, flies the taped gate course, lands |
| **`takeoff_hover.py`** | Real drone: autonomous takeoff to a hover through OFFBOARD |
| **`fly_min_snap_offboard.py`** | Flies the min-snap gate trajectory through PX4 OFFBOARD (Isaac or the real drone) |
| `course_replan.py` | In-flight replanning on the real drone |
| `preflight.py`, `accel_check.py`, `baro_check.py`, `flight_checks.py` | Preflight checks and in-flight failsafes |
| `attitude_bridge.py` | MPC setpoints → PX4 `SET_ATTITUDE_TARGET` |
| `sysid.py` | Identifies rotor and rigid-body parameters from PX4 logs |
| `analyze_vio_mpc_flight.py` | Scores an Isaac VIO + MPC flight |
| `starling2max_sitl_params.sh` | PX4 SITL parameters for the Starling (`spawn_starling.py` now sets them itself) |
| `courses/` | Real gate courses and their setup procedure |
| Docs | `STARLING_QUICK_RUN.md`, `VIO_MPC_TEST_PLAN.md`, `VOXL2_BRINGUP_WINDOWS.md`, `NEXT_TESTS.md`, incident report |

### Other folders

| Folder | What it holds |
|---|---|
| `docker/voxl2-tflite-gpu/` | Docker image that runs TensorFlow Lite on the VOXL 2's Adreno GPU (OpenCL); our YOLO runs at 27 fps |
| `Battery/` | Thevenin battery model of the Starling 2 Max, run on flight logs and plotted |
| `flight_logs/` | Real-drone logs by date: hover identification, drone measurements (cameras, extrinsics), course flights |
| `graphics/` | Every figure, GIF and video of the project (see its README for the naming) |
| `drone_msgs/` | ROS 2 message package (`MinSnapTrajectory`, `AttitudeThrustSetpoint`) |

## About this repository

Our project builds an autonomous racing drone: a quadrotor that flies through a course of gates on its own, with
no GPS and no pilot. It also compares three ways of controlling it: a classical PID controller, model predictive
control (MPC) and a reinforcement-learning (RL) policy. The drone is the ModalAI Starling 2 Max. Its VOXL 2 computer runs PX4 for low-level flight control and our software for everything above it.

The software is one pipeline, used the same way in simulation and on the drone:

1. **See the gates** (`vision/`). A YOLO11n detector, combined with a color detector, finds each gate in the
   front camera image. SQPnP then turns the gate's four corners into its position and orientation.
2. **Know where the drone is** (`control/vio.py`, `control/drift_filter.py`). Visual-inertial odometry estimates
   the drone's pose. Each gate seen corrects the odometry's drift, as in the Swift racing drone.
3. **Plan the path** (`Trajectory/`). A minimum-snap trajectory runs through the gates and is replanned in
   flight as the gate map improves.
4. **Fly it** (`control/`, `rl/`). The NMPC (CasADi) tracks the trajectory and sends attitude or body-rate and
   thrust commands to PX4 in OFFBOARD mode. The PID baseline and the RL policy (PPO) use the same interface,
   so the three can be compared on the same courses (`rl/compare.py`).

We developed and tested everything in **Isaac Sim** with the **Pegasus** simulator and **PX4 SITL** first,
then moved to the real drone:
- `workspace/` holds the Isaac scripts, and `ros2_nodes/` the simulated flight stack.
- `px4/` holds the real-drone flight programs, and `flight_logs/` what they recorded.
- The drone model in the simulator uses our own measurements of the real Starling: mass, thrust, motor lag,
  inertia and camera calibration (`workspace/STARLING2MAX_DYNAMICS.md`). That keeps sim and real flights
  comparable.

**Quick start in Isaac Sim:** open `workspace/spawn_starling.py` in the Script Editor and press Run, then
`sim_clock.py`, then a course (`spawn_gates_from_manifest.py`). Press Play and start PX4 SITL. Step by step,
with screenshots: [Running our repo in Isaac Sim](#running-our-repo-in-isaac-sim). The full staged procedure is
in `px4/STARLING_QUICK_RUN.md`.

**On the real drone:** `px4/VOXL2_BRINGUP_WINDOWS.md` covers setup, and `px4/fly_course_autonomous.sh` flies a
course.

### How it works, in pictures

| 1. See the gates | 2. Know where the drone is |
|:---:|:---:|
| <img src="graphics/gifs/2026-11-23_real-drone_onboard-hybrid-detection_2m.gif" width="100%" alt="Onboard camera view with the detected gate corners and estimated range drawn over a real gate"> | <img src="graphics/gifs/2026-11-18_slalom3-pink_swift-vio-vs-no-filter_v8a10.gif" width="100%" alt="Top-down plot and error plot comparing VIO with and without the gate drift filter"> |
| On the real drone: YOLO + color finds the gate's corners and SQPnP gives its pose (1.99 m measured vs 2.00 m by tape), 14 fps on the VOXL 2 | In Isaac: with the gate drift filter the VIO error stays under 0.4 m; without it the drone drifts into the first gate |
| **3. Plan the path** | **4. Fly it** |
| <img src="graphics/images/2026-10-23_3gate_min-snap-plan.png" width="100%" alt="Minimum-snap trajectory through three gates: 3D path, top and side views, speed, acceleration and attitude"> | <img src="graphics/images/diagram_control-block-diagram.png" width="100%" alt="Block diagram of the closed loop: min-snap reference, nonlinear MPC, quadrotor and extended Kalman filter"> |
| Minimum-snap trajectory through three gates, with the speed, acceleration and attitude it asks of the drone | The closed loop: min-snap reference → nonlinear MPC → PX4 and the drone, with the state estimate fed back |

| The real drone (CAD) | Its model in Isaac Sim |
|:---:|:---:|
| <img src="graphics/images/cad_starling2max-c29_iso.png" width="100%" alt="CAD render of the ModalAI Starling 2 Max"> | <img src="graphics/images/isaac_starling2max-c29-model_front.png" width="100%" alt="The Starling 2 Max model in Isaac Sim"> |

Every figure, GIF and video of the project, with what each one shows, is listed in
[`graphics/README.md`](graphics/README.md).

## Running our repo in Isaac Sim

**What you need** (the versions we used): Isaac Sim 4.5 with the Pegasus Simulator extension, PX4-Autopilot
v1.18 built for SITL (`make px4_sitl_default`), and ROS 2 Humble for the flight stack in `ros2_nodes/`. We ran
Isaac, PX4 and ROS 2 in separate containers that share one `/workspace` folder, so the paths below start with
`/workspace`. On a single machine the steps are the same; only the paths change.

<img src="graphics/images/isaac_gui_overview_starling-circle-course_annotated.png" width="100%" alt="Isaac Sim with the Starling spawned on the circle course: Window menu, Play and Stop, the Script Editor line and its output, the Stage tree and the front camera window marked 1 to 6">

*What you should see at the end (2026-12-15, Isaac Sim 4.5). ① Window menu ② Play / Stop: shows Pause while the
sim runs ③ the Script Editor line you run ④ its output: here PX4 has connected and the Starling's parameters are
set ⑤ Stage tree: the drone (`Iris` prim, Starling model), `groundPlane`, `SimClockGraph` and the `TestGates`
⑥ the drone's front camera.*

**1. Clone the repo where Isaac can see it.**

```bash
cd /workspace        # or your home folder
git clone https://github.com/Kentak-prog/Senior-Design-G1-Autonomous-Drone.git
```

<img src="graphics/images/terminal_git-clone.png" width="70%" alt="Terminal output of git clone for the repository, about 126 MiB">

`spawn_starling.py` finds the Starling model (`workspace/assets/starling2max_c29.usd`) on its own when the clone
is in `/workspace`, your home folder or Isaac's working folder, up to three folders deep.

**2. Start Isaac Sim** with an empty stage, or a Pegasus world such as Flat Grid. If the stage has no ground,
the spawn script adds one.

**3. Open the Script Editor:** Window ▸ Script Editor.

<img src="graphics/images/isaac_gui_window-menu_script-editor.png" width="40%" alt="Isaac Sim's Window menu with Script Editor marked">

**4. Run three scripts, one at a time.** Paste a line into the editor (①) and press Run (②, or Ctrl+Enter). You
can also open the file with File ▸ Open in the Script Editor and run it.

<img src="graphics/images/isaac_gui_script-editor_spawn-line.png" width="70%" alt="The Script Editor with the spawn_starling.py line typed in and the Run button marked">

```python
exec(open("/workspace/Senior-Design-G1-Autonomous-Drone/workspace/spawn_starling.py").read())
```
```python
exec(open("/workspace/Senior-Design-G1-Autonomous-Drone/workspace/sim_clock.py").read())
```
```python
import os; os.environ["GATES_MANIFEST"] = "/workspace/Senior-Design-G1-Autonomous-Drone/Trajectory/isaac_results/circle_course/circle_course.json"; exec(open("/workspace/Senior-Design-G1-Autonomous-Drone/workspace/spawn_gates_from_manifest.py").read())
```

The first spawns the drone, the second puts every ROS 2 topic on the sim clock, and the third places the
circle course's gates. For another course, point `GATES_MANIFEST` at its course file, for example
`Trajectory/isaac_results/3_gates/course/3_gate_course.json`.

**5. Check the output** (④). The spawn should print:
- `[starling] model: …/workspace/assets/starling2max_c29.usd`. If it says `Pegasus Iris USD, re-dimensioned`,
  the model wasn't found: check where you cloned the repo (step 1).
- `[init] ground: …`: the stage's own ground, or `added /World/groundPlane`.
- `[init] Done — press Play and start PX4 SITL.`

The gate script prints `gate_0`, `gate_1` and `gate_2` with their positions. A window with the drone's front
camera opens (⑥); it can open large, on top of everything, so drag it aside by its title bar. The Console fills
with `Waiting for first heartbeat`: that is Pegasus waiting for PX4, and it is normal until step 6.

**6. Start PX4 SITL** in a terminal. The spawn already started the simulation; if Play/Stop (②) shows Play
rather than Pause, press it first.

```bash
cd /workspace/PX4-Autopilot && PX4_SIM_MODEL=none_iris ./build/px4_sitl_default/bin/px4 ./ROMFS/px4fmu_common/ -s ./ROMFS/px4fmu_common/init.d-posix/rcS -i 0
```

<img src="graphics/images/terminal_px4-sitl_starling-params.png" width="85%" alt="Terminal output of PX4 SITL starting, connecting to Isaac Sim on TCP port 4560, then param show confirming MPC_THR_HOVER 0.14 and CA_ROTOR0_PX 0.095">

*PX4 starting (2026-12-15; the middle of its startup log is cut). `Simulator connected on TCP port 4560` means
it found Isaac. The three `unknown param: MPC_USE_HTE` errors are the spawn script setting a parameter this PX4
build doesn't have, which is harmless. `param show` confirms the Starling's values, e.g. `MPC_THR_HOVER` 0.14 and
`CA_ROTOR0_PX` 0.095.*

The spawn script finds PX4 and sets the Starling's parameters itself. Its output (④) then shows
`[px4] 25/26 Starling parameters set and read back (MPC_USE_HTE not in this PX4 build, harmless). Ready for
takeoff.` (it can take until the editor next refreshes to appear). Only if it says `Starling parameters NOT set`,
paste the `param set` lines it prints at `pxh>`.

**7. Fly.** At `pxh>`, `commander takeoff` hovers the drone. To fly the course with our flight stack (vision,
VIO, min-snap and the MPC), follow `px4/STARLING_QUICK_RUN.md` from Stage 1. If PX4 answers `Arming denied`,
run `ekf2 status`: it needs `local position: 1`. In SITL that comes from the simulated GPS, so `EKF2_GPS_CTRL`
must not be 0.

**If something goes wrong:** `workspace/reset_drone.py` puts the drone back upright at the takeoff spot without
restarting Isaac. Run the spawn script only once per Isaac process.

## Following along or forking

The project is built so each stage can be checked before the next one, and you can stop at any stage:

1. **No simulator needed.** Clone the repo and run the tests in any folder (`python3 <folder>/test_*.py`).
   `Trajectory/simulate_min_snap.py` plans a course, and `Trajectory/simulate_vio_mpc.py` flies it offline on
   VIO only, with plots.
2. **Isaac Sim.** Follow the quick start above. `rl/isaac/runner.py` flies the controllers through PX4, and the
   results land in `Trajectory/isaac_results/` and `rl/isaac/RESULTS_*.md`. To fly a different drone, add its
   numbers to `control/vehicles.py`.
3. **The real drone.** Bring up the VOXL 2 with `px4/VOXL2_BRINGUP_WINDOWS.md`, run the preflight checks, then
   `px4/takeoff_hover.py` before a gate course. Our own logs are in `flight_logs/`, by date, to compare against.

The [`graphics/`](graphics/) folder is the project's history in order: the file names start with the date, so
reading them in order shows how the drone went from a Python simulation to flying itself through a real gate.
