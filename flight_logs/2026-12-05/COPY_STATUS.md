# What was copied from the drone on 2026-12-05 (end of session)

Complete:
- `px4_runs/`: every slalom70_* run (01-45 that exist) and hover_check_01.
- `2026-12-05/`: PX4 logs, flight counter 86-101 and 107.
- `px4_logs_clock_reset/`: PX4 logs written after the clock reset, flight counter 102-106 and 108-115 (see its README).
- `vision/live_runs/one_gate_cam_03/`: detections.csv and px4_pose.csv only (pulled mid-run for the
  run 45 anchor analysis; the start of both files is zero bytes because the run reopened an old file).

INCOMPLETE: the drone's Wi-Fi link dropped during the camera copy. Still only on the drone, in
/data/repo/vision/live_runs/:
- slalom70_cam_01: copied except possibly the last few frames (5 of the last 20 jpgs are truncated);
  there is no overlay.mp4 on the drone for this one.
- slalom70_cam_02 (3.8 GB, overlay.mp4 36 MB): only a partial copy here.
- slalom70_cam_22 (647 MB, overlay.mp4 102 MB): not copied.
- slalom70_cam_23 (290 MB, no overlay): not copied.
- one_gate_cam_03 overlay.mp4 and raw_jpg: not copied (the camera was still recording; its video
  is written when it is stopped with Ctrl-C).

Not in git (too large; on the laptop that pulled them, and still on the drone): all `.ulg` PX4 logs,
raw camera frames (`raw_jpg/`) and overlay videos. The run CSVs/JSONs and camera detections are tracked.
