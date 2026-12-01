#!/bin/bash
# Fully autonomous taped-course flight on the Starling 2 Max: take off, fly the course, land.
#
# Run INSIDE the drone's container, from the repo root, with the MAVLink tee and the camera running:
#   cd /data/repo/docker/voxl2-tflite-gpu
#   ./run.sh bash px4/fly_course_autonomous.sh px4/courses/slalom3_lab_70.json slalom70_01
#
# One human confirmation ("Take off?") at the start; after that nothing waits for a keypress:
#   1. takeoff_hover.py   climbs straight up to HEIGHT above the start spot (0.1 m/s, the drone's climb cap),
#                         hovers HOLD_S, hands PX4 to Position mode. If it does not complete, STOP.
#   2. fly_min_snap_offboard.py --course-relative ... --anchor-camera --yes
#                         places the taped course from where the drone hovers, shifts it onto the camera's
#                         first gate (refuses if tape and camera disagree), flies it, LANDS at the end.
#   REPLAN=1 adds --replan: the camera keeps correcting the gates during the course and the min-snap path is
#   replanned in flight (px4/course_replan.py, in a background thread). Tested against a fake PX4 only so far.
# Every abort hands PX4 to Position mode (Land for violent motion); the pilot's kill switch overrides all.
#
# Settings (environment variables): HEIGHT (default 1.8 m), HOLD_S (3), V_MAX (0.4), A_MAX (0.5),
# MAX_ERROR (0.7), FINISH (1.5), REPLAN (0 = off), CONNECTION (udpin:127.0.0.1:14601),
# CAMERA (http://127.0.0.1:8091/latest.json)
set -u
COURSE=${1:?usage: fly_course_autonomous.sh <course.json> <run name>}
RUN=${2:?usage: fly_course_autonomous.sh <course.json> <run name>}
HEIGHT=${HEIGHT:-1.8}; HOLD_S=${HOLD_S:-3}; V_MAX=${V_MAX:-0.4}; A_MAX=${A_MAX:-0.5}
MAX_ERROR=${MAX_ERROR:-0.7}; FINISH=${FINISH:-1.5}; REPLAN=${REPLAN:-0}
EXTRA=(); [ "$REPLAN" = "1" ] && EXTRA+=(--replan)
CONNECTION=${CONNECTION:-udpin:127.0.0.1:14601}; CAMERA=${CAMERA:-http://127.0.0.1:8091/latest.json}
export PYTHONPATH=/repo/.pylibs PYTHONIOENCODING=utf-8
OUT=/repo/px4_runs/$RUN
if [ -e "$OUT" ] || [ -e "${OUT}_takeoff" ]; then
  echo "REFUSING: $OUT or ${OUT}_takeoff already exists; pick a new run name so nothing is overwritten."
  exit 2
fi
[ -f "$COURSE" ] || { echo "REFUSING: no course file $COURSE"; exit 2; }

echo "=== 1/2 takeoff to $HEIGHT m (then Position mode) ==="
python3 px4/takeoff_hover.py --height "$HEIGHT" --climb-rate 0.1 --hold-s "$HOLD_S" --end hold \
  --connection "$CONNECTION" --out-dir "${OUT}_takeoff"
rc=$?
if [ $rc -ne 0 ]; then
  echo "=== takeoff did not complete (exit $rc): the course is NOT flown. PX4 is in Position mode or landing;"
  echo "    pilot: land it (sticks, or Stabilized). Logs: ${OUT}_takeoff"
  exit $rc
fi

echo "=== 2/2 course $COURSE (camera-anchored$([ "$REPLAN" = "1" ] && echo ", replanning in flight")), then land ==="
python3 px4/fly_min_snap_offboard.py --yes --course-relative "$COURSE" --anchor-camera --yaw-mode next_gate \
  --v-max "$V_MAX" --a-max "$A_MAX" --max-error "$MAX_ERROR" --finish-dist "$FINISH" \
  --camera-url "$CAMERA" --connection "$CONNECTION" --out-dir "$OUT" ${EXTRA[@]+"${EXTRA[@]}"}
rc=$?
if [ $rc -ne 0 ]; then
  echo "=== course not completed (exit $rc). If it refused before flying, the drone is still hovering in Position"
  echo "    mode: pilot lands it. Logs: $OUT"
fi
exit $rc
