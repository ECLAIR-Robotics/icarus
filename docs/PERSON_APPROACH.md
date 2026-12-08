# MARS person approach

The demo detects each person's bounding box and COCO keypoints with YOLO11n Pose. The posture rule looks for a near-horizontal shoulder-to-hip axis, a visible thigh extending in the same direction, and a wide box. It handles side-on views and can report `unknown` for head-on, cropped, or occluded poses. A motion target also needs fresh stereo depth on the torso near floor level. The demo treats lying on the floor as the signal to approach.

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

View `/icarus/person_approach/image` with a best-effort ROS image viewer to see each box, posture label, and skeleton. Try standing, sitting, crouching, and lying on the floor at several angles. Check that a person lying side-on roughly 2–3 m away gets an accurate box, `confirmed` status, and a proposed goal about 1.5 m short of their torso. Cover the camera or remove the target and check that the proposed goal stops publishing. A missing stereo stream leaves the node in `waiting_for_stereo`.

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

With a clear indoor path, a stationary volunteer and an operator ready at the robot's Stop control, use Innate's map-free navigation mode and run:

```bash
ros2 launch icarus person_approach.launch.py enable_motion:=true
```

Arm from a second robot terminal. Arming lasts 10 seconds and permits one goal after three fresh confirmations. The goal is capped at 2 m of displacement. The approach cancels on Stop, stale input, lost or moved target, an unconfirmed slow profile, or timeout.

```bash
ros2 service call /icarus/person_approach/arm std_srvs/srv/Trigger '{}'
ros2 service call /icarus/person_approach/stop std_srvs/srv/Trigger '{}'
```

Verify that the robot stops short of the volunteer, then test an obstructed path and target loss. If the node can't confirm cancellation, use the robot's Stop control.
