# Senior-Design-G1-Autonomous-Drone

Autonomous Racing Drone: From Simulation to Deployment. Senior design (Engineering Design 2), Group 1, 2026.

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
`sim_clock.py`, then a course (`spawn_gates_from_manifest.py`). Press Play and start PX4 SITL. The full
staged procedure is in `px4/STARLING_QUICK_RUN.md`.

**On the real drone:** `px4/VOXL2_BRINGUP_WINDOWS.md` covers setup, and `px4/fly_course_autonomous.sh` flies a
course.
