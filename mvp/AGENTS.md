# ICARUS MVP handoff

## Workspace

- Work in `~/icarus` on the `mvp` branch. The robot is MARS (`mars-the-15th`), a Jetson Orin Nano running ROS 2 Humble over Zenoh. The robot runtime is the separate `~/innate-os` checkout. The `~/icarus-yolo` worktree is a separate person-approach prototype. The current MVP lives here.
- Read [the repository agent guide](../AGENTS.md) for the broader stack. Keep MVP changes in ICARUS. The approach uses the existing MARS camera, head, TF, Nav2, and speaker interfaces. It generates a temporary Nav2 behavior tree for its own goal, leaving Innate's installed tree intact.
- Check `git status --short --branch` before working and preserve existing changes.

## Run on the robot

The Jetson detector environment present at handoff is `person_detection/.venv`. `stream_jetson.sh` also supports `.venv-jetson` and prefers it when present. In a Bash shell, load the robot's ROS underlay and Zenoh configuration:

```bash
cd ~/icarus
source /opt/ros/humble/setup.bash
source ~/innate-os/ros2_ws/install/setup.bash
source ~/innate-os/config/dds/setup_dds.zsh
```

Run one detector at a time to limit Jetson GPU and memory use.

| Task | Command from `~/icarus` |
| --- | --- |
| Annotated HTTP video and depth panel | `bash person_detection/stream_jetson.sh --stereo --stream-host 0.0.0.0` |
| Observe XYZ and preview the goal | `person_detection/.venv/bin/python mvp/approach_person.py --stream-host 0.0.0.0` |
| Run continuous detection and approach with Innate Nav2 | `person_detection/.venv/bin/python mvp/approach_person.py --drive --stream-host 0.0.0.0` |

The stream defaults to port `8766`. The robot's verified Wi-Fi URL on December 8, 2026 was `http://10.159.66.80:8766/`. Use `hostname -I` if its address changes. With an SSH tunnel, use a loopback bind and forward local port `8766` to `127.0.0.1:8766` on the robot. See [the detector README](../person_detection/README.md#stream-the-mars-stereo-camera-with-distances).

Observation mode moves the head and plays the detection alert. `--drive` enables base motion and requires CUDA. Use a clear path and an operator at the robot's Stop control for physical approach tests. Innate must be in map-free or saved-map navigation mode. `Ctrl+C` stops the loop and requests cancellation of the active motion.

## Code and interfaces

| Location | Role |
| --- | --- |
| [detect_lying.py](../person_detection/detect_lying.py) | Existing YOLO26s Pose and lying-person heuristic. `LyingPoseDetector` shares video inference with the approach script. It also accepts a TensorRT engine via `--weights`. |
| [detect_lying_video.py](../person_detection/detect_lying_video.py) | Video input, numbered bounding boxes, and `torso_depth_sample`, which uses the median of enough valid depth pixels near the visible torso. The HTTP panel reports optical-axis depth in meters. |
| [ros_camera.py](../person_detection/ros_camera.py) | Compressed color capture and aligned depth decoding. It checks matching capture timestamps, frame IDs, and dimensions. `16UC1` is millimeters and `32FC1` is meters. |
| [mjpeg_stream.py](../person_detection/mjpeg_stream.py) | Browser page at `/`, MJPEG at `/video`, and current readings at `/status`. It handles multiple detections, unavailable depth, and stale video. |
| [approach_person.py](approach_person.py) | Synchronizes camera inputs, projects torso XYZ, controls the head, runs the detection and approach loop, and serves the annotated video and approach status on the web port. |

The inputs are `/mars/main_camera/left/image_rect_color/compressed`, `/mars/main_camera/depth/image_rect_raw`, and `/mars/main_camera/left/camera_info`. The approach matches their timestamps, uses the camera projection and rectification, then transforms the torso point into `odom` at capture time. It publishes `/icarus/mvp/person_xyz` (`PointStamped`) and `/icarus/mvp/approach_goal` (`PoseStamped`). The HTTP depth reading and the approach's XYZ are different measurements.

## Current approach behavior

1. Command the head to **−5°** using `/mars/head/set_position` and wait for feedback on `/mars/head/current_position` before processing frames. The live head was about −15.1° when the user asked to raise it 10°. Use the fixed setpoint on every run so the angle does not accumulate. The per-run Nav2 tree also uses −5° during replanning.
2. In **Detection**, use short Nav2 scan turns. Stop scanning when a target is eligible, then confirm it in **three consistent observations** with valid stereo depth, TF, and a torso near floor level. Play Innate's `steam_train` motor preset when dispatching each approach, or on the first confirmation in observation mode. The script renders the preset to mono PCM and plays it asynchronously with `aplay`.
3. Use a nominal **0.05 m** stand-off from the front of the base footprint to the torso. The configured footprint extends 0.25 m forward of the base origin, so the goal places that origin 0.30 m from the detected torso. The goal faces the target and must be within 2 m of the starting pose. Nav2's position tolerance exceeds 0.05 m, so the physical clearance can vary.
4. In **Approach**, send a goal through `/internal_navigate_to_pose` with a temporary tree based on the installed `mars_nav/config/nav_to_pose.xml`. The tree selects the original planner and goal checker for the current mode and keeps the head setpoint. It removes the stock recovery `Spin` and `BackUp` nodes for this approach. After the action reaches a terminal state, resume detection and suppress a repeat approach while the last target remains visible.
5. After sending, keep the committed target in `odom` and use the base pose to check stand-off. This handles the person filling or leaving the camera frame at close range. If the person moves after dispatch, the goal stays at the original coordinates. Nav2's obstacle checks and the script's approach timeout, stand-off limit, stale base transform check, and manual cancellation still apply. Saved-map mode also waits for `/localization/status` to report `localized` or `localized_low_confidence`, and cancels if localization is lost during the approach.

## Findings and verification

- A physical run turned about 90° and stopped. The logs showed that the robot had lost saved-map localization, `GridBased` rejected the path repeatedly, and Nav2 ran its recovery spin before aborting. Look in `~/.ros/log/` for the latest `bt_navigator_*`, `planner_server_*`, `controller_server_*`, and script log. The historical failed run is in `python_69431_1796706365591.log`.
- Later planner-only checks found a route 0.5 m straight ahead after localization recovered. Both planners still rejected a candidate near the previous target. The failed map goal was near high-cost cells. Removing the recovery spin addresses the unexpected turn. A valid path is still required for the approach.
- On the Jetson, live RGB, depth, camera calibration, and transforms matched at 640×480. The detector's live video and depth panel were verified over HTTP. Synthetic tests covered known depth values and missing or invalid depth.
- Isolated mock ROS tests covered startup head position, projection and stand-off geometry, goal dispatch and cancellation, continuing after vision loss, cancellation on stale base TF or lost map localization, and removal of recovery turns. The latest run rendered the actual steam-train PCM and sent it to ALSA's silent `null` device once at confirmation, before any goal in the test. Audible speaker playback and a complete physical run with the latest changes remain unverified.
