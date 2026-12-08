# SLAM navigation on MARS: mapping and navigating at once

Innate's mode manager runs mapping and navigation as alternatives. Mapping mode
activates `slam_toolbox` alone; navigation mode activates Nav2 against a saved
map plus AMCL and takes `slam_toolbox` down. This is why the robot can map or
navigate, but not both.

`icarus slam_navigation.launch.py` keeps the stack in **mapping mode** — so
SLAM Toolbox owns `map -> odom`, the live `/map` keeps growing, and Innate's
map saving and memory recording keep working — and raises the Nav2 nodes that
plan in the map frame on top of it:

```
slam_toolbox (mapping)  ->  /map, map -> odom
                              |
                              v  static layer
navigation/planner_server, controller_server, behavior_server,
velocity_smoother, bt_navigator        (raised by the supervisor)
```

`navigation_amcl`, `navigation_map_server` and `null_map_node` stay down:
only one process may publish `map -> odom`, and here that is SLAM Toolbox.

This has not been validated on a robot. Keep the robot supervised, keep teleop
and the physical stop within reach, and drive the first goals in a clear area.

## Demo sequence

Rehearse this end to end once before showing it. The first run on hardware is
where a lidar that is not publishing, or a dependency the robot is missing,
will surface — not in the meeting.

In the ICARUS checkout on the robot, after pulling:

```bash
scripts/build.sh
```

Open a fresh shell (the robot's `~/.zshrc` sources Innate and the overlay),
put the robot on the floor in a clear area, and keep the stop within reach:

| # | Run | What it shows |
|---|---|---|
| 1 | `ros2 topic echo /nav/current_mode --once` | Innate's stack is up and reporting its mode |
| 2 | `ros2 launch icarus slam_navigation.launch.py` | the log line `SLAM navigation active` |
| 3 | `scripts/slam-nav-check.sh`, second shell | every line `ok`, exit status 0 |
| 4 | teleop a few metres from the app | the live `/map` growing in Foxglove |
| 5 | `ros2 topic pub --once /goal_pose ...` (below) | the robot drives a goal inside the map it is still building |

Step 3 is the demonstration by itself: it prints `slam_toolbox` active and
owning `map -> odom` while all five Nav2 nodes are active alongside it — the
thing the stock stack cannot do, since its mode manager runs mapping and
navigation as alternatives. Steps 4 and 5 are the live proof.

If bring-up refuses, the supervisor gives the reason on one line, in the log
and on `/icarus/slam_navigation/status`. The common ones are another owner of
`map -> odom` still active (re-enter mapping mode from the app and retry) and
no `/map` (check `ros2 topic hz /scan`).

## Showing it in Foxglove

`foxglove/icarus-slam.json` is a ready-made layout. In Foxglove Studio:
**Layout menu → Import from file…** → pick that file, then connect with
**Open connection → Foxglove WebSocket → `ws://localhost:8765`** (sim) or
`ws://<robot>:8765`.

It opens four panels:

| Panel | Shows |
|---|---|
| 3D, frame `map` | `/map` (the live SLAM map), `/scan`, `/navigation/plan`, `/local_plan`, TF |
| Raw Messages | `/nav/current_mode` — stays `mapping` |
| Raw Messages | `/icarus/slam_navigation/status` — reads `active` |
| Log | the supervisor's own log lines |

The two Raw Messages panels are the point: `mapping` and `active` at the same
time is the thing stock Innate cannot do. The 3D panel's click-to-publish tool
is already pointed at `/goal_pose`, so a **Publish → Pose** click sends a goal
through the supervisor's relay.

If the import is refused by your Foxglove version, build it by hand: a 3D panel
with display frame `map` and those topics enabled, plus Raw Messages on the two
topics above.

### A lighter browser view

`web/index.html` is a self-contained page that talks to rosbridge directly --
no Foxglove account, no install. Open the file in a browser (or serve the repo
with `python3 -m http.server --bind 127.0.0.1`) and point it at
`ws://localhost:9090` for the sim, or `ws://<robot>:9090` on MARS.

It draws the live `/map`, the robot's pose composed from `map -> odom` and
`odom -> base_link`, the Nav2 plan and the trail, and shows `/nav/current_mode`
beside `/icarus/slam_navigation/status` -- the pair that makes the point.
Clicking the map publishes a `/goal_pose`.

### Driving the demo

`slam_demo` performs the whole sequence hands-free, narrating each step so you
can talk over it:

```bash
ros2 run icarus slam_demo                      # explore, then 2 goals
ros2 run icarus slam_demo --ros-args -p goals:=1 -p explore:=false
```

It teleops the robot to grow the map, then picks goals from mapped free space
and sends them on `/goal_pose`, reporting how many poses Nav2 planned. Run it
in a second shell while `slam_navigation.launch.py` holds the stack up.

**On the robot, this drives the real base.** Keep the stop within reach and run
it in a clear area; `explore:=false` skips the teleop phase and only sends goals.

## Trying it in the simulator first

Innate's simulator runs the same `mars_nav` stack, so the whole sequence can be
rehearsed there with nothing to crash into. The sim's own container cannot see
ICARUS code, so run the node from the dev container joined to the sim's network:

```bash
cd innate-os && ./innate-sim up        # host; web UI at https://localhost
scripts/docker-build.sh                # once (pulls Innate's sim-deps base image)
scripts/docker-shell.sh --sim
scripts/build.sh && source $ICARUS_WS/install/setup.zsh
ros2 launch icarus slam_navigation.launch.py
```

Watch it in Foxglove Studio -- the sim always runs a bridge, no setup needed:
**Open connection -> Foxglove WebSocket -> `ws://localhost:8765`**. In a 3D
panel add `/map` (the live SLAM map), `/navigation/global_costmap/costmap`,
`/scan`, TF, `/navigation/plan` (the planned path) and `/local_plan` (what MPPI
is following). Drive the robot from the web app to grow the map, then send a
goal with the 3D panel's **Publish** tool set to `/goal_pose`
(`geometry_msgs/PoseStamped`), or from a shell with `ros2 topic pub`.

The web app at https://localhost shows the map growing as usual, but hides its
go button in mapping mode -- goals come from `/goal_pose`. `scripts/slam-nav-check.sh`
works in the dev container too.

## Prepare

Install the ICARUS overlay on MARS with `scripts/setup.sh --robot` (and
`scripts/build.sh` after later pulls). In a fresh robot shell — the robot's
`~/.zshrc` already sources Innate and the overlay — check:

```bash
ros2 pkg prefix icarus
ros2 topic echo /nav/current_mode --once
ros2 topic hz /scan
ros2 topic hz /odom
```

The normal Innate stack must be running (`innate` reports the mode; do not
stop `mode_manager`). SLAM Toolbox maps from `/scan`, so a healthy lidar and
odometry are the whole input. The map starts empty at the robot's current pose
every time mapping mode is entered: this builds a new map, it does not extend
a saved one.

## Run

```bash
ros2 launch icarus slam_navigation.launch.py
```

The supervisor switches Innate to mapping mode if it is not there already,
waits for `/map` and `map -> odom`, then configures and activates the Nav2
nodes in order and holds them up. It logs `SLAM navigation active` when the
stack is ready, and refuses to start if anything else is still publishing
`map -> odom`.

Launch arguments: `enter_mapping_mode:=false` (refuse to switch modes, require
mapping mode already selected in the app), `relay_goals:=false`,
`goal_topic:=/goal_pose`, `startup_timeout:=120.0`, `watchdog_period:=5.0`.

## Verify

From a second sourced shell, `scripts/slam-nav-check.sh` prints the whole
picture pass/fail and exits non-zero if anything is wrong. What it checks, by
hand:

```bash
ros2 topic echo /icarus/slam_navigation/status --once   # active
ros2 lifecycle get /slam_toolbox                        # active
ros2 lifecycle get /navigation/planner_server           # active
ros2 lifecycle get /controller_server                   # active
ros2 lifecycle get /bt_navigator                        # active
ros2 run tf2_ros tf2_echo map base_link
ros2 topic hz -w 5 /navigation/global_costmap/costmap_updates
```

The global costmap must show the same walls the live map does, and must keep
growing as the robot drives (`always_send_full_costmap` is false, so the
updates arrive on `costmap_updates`, not on `costmap`).

Before driving anything, ask the planner for a path without sending it to the
controller. This exercises the live map, the global costmap and the planner
with the robot standing still:

```bash
ros2 action send_goal /navigation/compute_path_to_pose \
  nav2_msgs/action/ComputePathToPose \
  '{goal: {header: {frame_id: map}, pose: {position: {x: 1.0, y: 0.0}, orientation: {w: 1.0}}},
    planner_id: GridBased, use_start: false}'
```

A returned path means the whole map-frame chain works; `Failed to create plan`
with a goal inside mapped free space means the costmap is not seeing the SLAM
map.

Watch CPU, memory and temperature on the Jetson throughout: SLAM Toolbox, two
costmaps and MPPI run concurrently here, which nothing in the stock stack does.

## What to watch for

When SLAM Toolbox closes a loop it moves the map frame under the robot: the
global costmap repaints and the pose jumps. A path in flight can become
invalid, and Nav2 answers with a replan or one of its recovery behaviours.
Expect that on the first loop through a room, and keep goals short while
judging it.

The supervisor reports on `/icarus/slam_navigation/status`: `starting`,
`active`, `degraded: <nodes>` while it re-raises a node that crashed and
respawned, `released` after a clean stop, and `failed: <reason>` when bring-up
refused. Its log says the same in longer form.

## Sending goals

Innate's `navigate_to_pose` router rejects goals while the mode is `mapping`,
unless the goal names a planner frame itself. The supervisor subscribes to
`/goal_pose` and forwards each pose with that override, so a **2D Goal Pose**
click in Foxglove or RViz navigates normally. From a shell:

```bash
ros2 topic pub --once /goal_pose geometry_msgs/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: 1.5, y: 0.0}, orientation: {w: 1.0}}}'
```

Any other client does the same by setting `behavior_tree: "navigation"` on its
`NavigateToPose` goal (`BasicNavigator.goToPose(pose, behavior_tree="navigation")`
in a skill). The webapp's map does not: it hides its go button in mapping mode
and sends no override, so drive from `/goal_pose` while this is running.

The planner has `allow_unknown: false`, so goals must lie in space the robot
has already observed as free. Teleoperate into new rooms, let the map fill in,
then send goals there. Each goal replaces the previous one; `/nav/cancel_navigation`
still stops navigation.

## Saving the map

The mode is `mapping`, so Innate's normal save works unchanged — save from the
app or call `/nav/save_map`. Saving does not end the session; mapping and
navigation continue. Switch to navigation mode afterwards to run on the saved
map with AMCL in the usual way.

## Roll back

Ctrl-C the launch. The supervisor stands the Nav2 nodes back down and leaves
the stack in plain mapping mode, with SLAM Toolbox still running. Select a
mode in the app, or `innate restart`, to return to normal operation; nothing is
persistent and nothing in `innate-os` is modified.

If the mode changes while the supervisor runs (someone selects navigation in
the app), it logs that it is releasing Nav2 to the mode manager and stops
managing those nodes — the mode manager's own startup then owns them.
