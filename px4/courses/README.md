# Taped courses for `fly_min_snap_offboard.py --course-relative`

A course file lists the gates as measured with a tape from the **start spot** (the taped spot the drone
takes off from) and the **start heading** (the direction the drone faces there).

| Field | Meaning |
|---|---|
| `ahead` | m along the start heading to the gate center |
| `left` | m to the left of the start heading (negative = right) |
| `height` | m from the floor to the gate center (needs the rangefinder; or use `up`, m above the start hover) |
| `yaw_deg` | how far the gate is turned from the start heading, + = turned left (CCW seen from above) |
| `side` | inner opening, m (default 0.8636, the pink 36" gates) |

The script places the course from where the drone **hovers when the script starts**, so hover over the
start spot, facing the start heading. With `--anchor-camera` it then measures the first gate with the camera
and shifts the whole course onto it (translation only), refusing if the camera and the tape disagree by
more than `--anchor-max-xy` (0.5 m) or `--anchor-max-z` (0.3 m), or the gate faces more than 15 deg differently.
One gate can't separate a heading error from a position error, so a wrong heading shows up as gates 1 and 2
being off: face the start heading carefully (tape a line).

## Measuring
1. Tape the start spot and a heading line (a 2 m tape along the start heading).
2. For each gate: distance along the heading line (`ahead`) and square off to the gate center (`left`).
   Height of the center from the floor (`height`).
3. `yaw_deg`: the angle between the gate's flight direction and the heading line.

## Files
- `slalom3_lab.json`: the Isaac 3-gate slalom (`rl/tracks/slalom3_pink36.json`) layout at the lab stands'
  height (1.9 m). About 16 x 7 m of floor. Edit it to what you actually tape out.
- `slalom3_lab_70.json`: the same slalom at 70% of the distances (legs 3.2-3.6 m), about 11.6 x 4.7 m of
  floor. Flight procedure: `slalom3_lab_70_PROCEDURE.md`; floor layout: `slalom3_lab_70_layout.png`;
  one-command flight: `px4/fly_course_autonomous.sh`.

## Check the plan before flying (no drone needed)
```
python3 px4/fly_min_snap_offboard.py --plan-only --course-relative px4/courses/slalom3_lab.json --start 0 0 1.9 --heading 0 --v-max 0.4 --a-max 0.5 --finish-dist 1.5 --out-dir px4_runs/slalom_plan
```
