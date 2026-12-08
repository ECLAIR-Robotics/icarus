# RTAB-Map on MARS: hardware trial

This is an experimental, opt-in replacement for Innate's mapping process. It
has not been validated on a robot. Keep the robot under direct supervision and
use manual control for the first mapping trials. Do not rely on autonomous
navigation until sensor data, the map, localization and obstacle avoidance have
been checked on the physical robot.

## Prepare

On MARS, install the ICARUS overlay with `scripts/setup.sh --robot` and confirm
that the pinned Innate revision matches the robot. The installer uses rosdep;
resolve any reported dependency errors before proceeding. In a fresh robot
shell, verify `ros2 pkg prefix icarus` and `ros2 pkg prefix rtabmap_slam`.
Source the robot's normal Innate/Zenoh environment and the ICARUS overlay in
the shell used to launch navigation. The RTAB-Map ROS 2 Humble package must be
available for the robot's architecture.

Before replacing anything, use `innate view` to identify the navigation pane
and record the current mode and selected map. Back up any maps you need using
the robot's normal procedure. Confirm teleoperation and the physical stop are
working, and clear the trial area.

## Check the inputs

With the normal robot stack running, inspect the following in a sourced robot
shell. `topic info --verbose` reports publishers and QoS; `topic hz` should
show streams continuing while the head moves. Stop each `topic hz` with Ctrl-C.

```bash
ros2 topic info /mars/main_camera/left/image_rect_color --verbose
ros2 topic info /mars/main_camera/depth/image_rect_raw --verbose
ros2 topic info /mars/main_camera/left/camera_info --verbose
ros2 topic hz /mars/main_camera/left/image_rect_color
ros2 topic hz /mars/main_camera/depth/image_rect_raw
ros2 topic hz /scan
ros2 topic hz /odom
ros2 run tf2_ros tf2_echo base_link odom
```

Inspect image headers, encodings, dimensions and calibration without printing
image arrays. Verify color and depth are registered, timestamps share the
robot clock, and TF connects both camera and laser frames to `base_link` as the
head moves. The pinned camera configuration describes depth as `16UC1` in
millimetres. Topic names and matching dimensions alone do not establish
registration or calibration. The adapter checks some prerequisites on
activation, but those checks cannot prove geometric registration or map
quality. Hardware-specific topic remaps can be passed as launch arguments.

## Trial

Stop the existing `mars_nav mode_manager.launch.py` in its Innate navigation
pane while leaving the rest of the robot stack running. Verify that the old
`/mode_manager` and `/slam_toolbox` have disappeared before launching from a
separate sourced shell:

```bash
ros2 launch icarus navigation.launch.py
```

This starts the pinned Innate navigation launch with the mapper action replaced
by the ICARUS lifecycle adapter. It does not alter Innate OS or make the change
persistent across `innate restart` or reboot. The normal mode manager controls
mapping, saved-map navigation and map-free mode. It may start in any of these
modes based on its saved state; select mapping through the normal Innate UI.
Only one mapping/localization source may publish `map -> odom` at a time.

Check `ros2 lifecycle get /slam_toolbox`, `ros2 topic info /map --verbose`,
`ros2 run tf2_ros tf2_echo map base_link`, and the adapter and RTAB-Map logs.
An active mapper should produce a changing map and transform while the robot
moves. Inspect the map at rest and on a short, slow, manually driven loop. Check
walls, free space, repeated features, and head movement for distortion. Save a
new occupancy map through Innate and verify the saved map and localization
before attempting navigation. Observe CPU, memory, temperature, throttling,
sensor rates and latency throughout the trial. The simulated experiment does
not establish Jetson performance, loop closure, or real-world accuracy.

Each mapping activation creates a new directory under `~/icarus-maps` with a
configuration snapshot, log and RTAB-Map database. Stopping mapping closes the
database; saving an Innate occupancy map does not create a resumable RTAB-Map
session. Database resumption is not implemented. Preserve the session folder
and the separately saved occupancy map for analysis. The adapter stops its
mapper on detected failure; investigate before restarting navigation.

## Roll back

Stop the ICARUS launch with Ctrl-C and wait for its processes to exit. In the
original Innate navigation pane, restart the normal launch with
`ros2 launch mars_nav mode_manager.launch.py`, or use `innate restart` to
restore the normal full stack. Confirm only one mode manager and mapper are
present and check the selected map and mode before moving. A reboot or Innate
restart also restores the stock launch; no automatic deployment is configured.
