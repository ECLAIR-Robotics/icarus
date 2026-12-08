# MARS person approach

The demo detects each person's bounding box and COCO keypoints with YOLO11n Pose. The posture rule looks for a near-horizontal shoulder-to-hip axis, a visible thigh extending in the same direction, and a wide box. It handles side-on views and can report `unknown` for head-on, cropped, or occluded poses. A motion target also needs fresh stereo depth on the torso near floor level. The demo saves the last confirmed lying position and waits until the person gets up before proposing an approach.

## Setup on MARS

Use ROS 2 Humble and the robot's normal Zenoh environment. If the robot lacks the ICARUS overlay or the ROS dependencies in `package.xml`, run the repository's robot setup first.

```bash
scripts/setup.sh --robot
scripts/setup_person_approach.sh
scripts/build.sh
source ~/icarus_ws/install/setup.bash
```

The pose setup downloads and verifies the [official YOLO11n Pose checkpoint](https://docs.ultralytics.com/models/yolo11/) under `~/.cache/icarus/person_approach`. It creates a Python 3.10 virtual environment that can use ROS's system packages and tests CUDA by running the model. If the Jetson lacks CUDA-enabled PyTorch and matching torchvision, install them for its JetPack. You can also pass local wheel files via `ICARUS_TORCH_WHEEL` and `ICARUS_TORCHVISION_WHEEL` when running the setup script. [NVIDIA Jetson PyTorch installation](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)

`scripts/setup_person_approach.sh --download-only` fetches just the checkpoint. Everything after setup runs locally. The launch defaults to the virtual environment and checkpoint from setup. Use `python_executable:=` and `weights:=` to select different paths.

## Verify with motion disabled

```bash
ros2 launch icarus person_approach.launch.py
```

In another robot terminal with the overlay sourced:

```bash
ros2 topic echo /icarus/person_approach/status
ros2 topic echo /icarus/person_approach/proposed_goal
```

View `/icarus/person_approach/image` with a best-effort ROS image viewer to see each box, posture label, and skeleton. Try standing, sitting, crouching, and lying on the floor at several angles. Have one person lie down side-on roughly 2–3 m away. Check for `confirmed` and `saved_lying_xy_m`. Have them stand up in view near the saved spot. After two consecutive upright detections, the proposed goal should appear about 1.5 m short of the saved spot. Have them walk away and verify the saved coordinates stay fixed. A missing stereo stream leaves the node in `waiting_for_stereo`.

The node pairs `/mars/main_camera/left/image_rect_color`, `/mars/main_camera/depth/image_rect_raw`, and `/mars/main_camera/left/camera_info` by timestamp. It needs calibrated, aligned streams and TF from the camera to `odom`. The approach uses Innate's `/navigate_to_pose` action.

## Run a supervised approach

In the robot's own `~/innate-os/config/settings.yaml`, set these values in the existing global `/**` block, then reload Innate with `innate restart`. This caps all Innate Nav2 motion while the settings are in place.

```yaml
/**:
  ros__parameters:
    nav:
      max_speed: 0.18
      max_angular_speed: 0.45
```

With a clear indoor path, one volunteer in view and an operator ready at the robot's Stop control, use Innate's map-free navigation mode and run:

```bash
ros2 launch icarus person_approach.launch.py enable_motion:=true
```

Arm from a second robot terminal, then have the volunteer lie down and stand again within the 20-second arming window. Three consistent lying frames confirm the floor position. Two upright detections overlapping the last lying box trigger the approach. The goal is capped at 2 m of displacement and stays fixed after being sent, even if the volunteer walks away. The approach cancels on Stop, stale or unusable stereo, missing base TF, an unconfirmed slow profile, or timeout.

```bash
ros2 service call /icarus/person_approach/arm std_srvs/srv/Trigger '{}'
ros2 service call /icarus/person_approach/stop std_srvs/srv/Trigger '{}'
```

Verify that the robot stops short of the saved spot. Then test an obstructed path and an interrupted stereo stream.

For continuous operation during the demo, launch with both motion flags. In this mode, each new lie-down and get-up sequence can start one approach as soon as navigation is ready.

```bash
ros2 launch icarus person_approach.launch.py enable_motion:=true continuous_motion:=true
```

The Stop service and navigation faults disable continuous operation until relaunch. Ctrl+C requests cancellation and waits up to three seconds for Nav2 to report a result. Use the robot's Stop control immediately for unexpected motion and verify that the robot is stationary before closing SSH.
