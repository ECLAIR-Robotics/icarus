#!/usr/bin/env bash
# Read-only snapshot of SLAM navigation on the robot; moves nothing.
# Run in a sourced robot shell while slam_navigation.launch.py is up.
set -uo pipefail

if ! command -v ros2 >/dev/null || ! command -v timeout >/dev/null; then
    echo 'Run this in a sourced ROS shell with ros2 and timeout available.' >&2
    exit 1
fi

failed=0

query() {
    printf '\n> %s\n' "$*"
    timeout -k 3 10 "$@" || { echo 'Query failed or timed out.' >&2; failed=1; }
}

expect_state() {
    local node="$1" wanted="$2" state
    state=$(timeout -k 3 10 ros2 lifecycle get "/$node" 2>/dev/null | cut -d' ' -f1)
    if [ "$state" = "$wanted" ]; then
        printf '  ok    %-32s %s\n' "$node" "$state"
        return
    fi
    printf '  FAIL  %-32s %s (wanted %s)\n' "$node" "${state:-unreachable}" "$wanted"
    failed=1
}

query ros2 topic echo /icarus/slam_navigation/status --once
query ros2 topic echo /nav/current_mode --once

printf '\n> Nav2 planning on the live map (all active)\n'
for node in slam_toolbox navigation/planner_server controller_server \
            behavior_server velocity_smoother bt_navigator; do
    expect_state "$node" active
done

printf '\n> Only slam_toolbox owns map -> odom (none of these active)\n'
for node in navigation_amcl navigation_map_server null_map_node mapfree/planner_server; do
    state=$(timeout -k 3 10 ros2 lifecycle get "/$node" 2>/dev/null | cut -d' ' -f1)
    if [ "$state" = "active" ]; then
        printf '  FAIL  %-32s active (must be inactive or unconfigured)\n' "$node"
        failed=1
    else
        printf '  ok    %-32s %s\n' "$node" "${state:-unreachable}"
    fi
done

printf '\n> map -> odom transform\n'
tf_line=$(timeout -k 3 15 stdbuf -oL ros2 run tf2_ros tf2_echo map odom 2>/dev/null \
    | grep -m1 'Translation' || true)
if [ -n "$tf_line" ]; then
    echo "  ok    slam_toolbox is publishing map -> odom  ${tf_line#- }"
else
    echo '  FAIL  no map -> odom; SLAM is not localizing'
    failed=1
fi

query ros2 topic info /map --verbose
printf '\n> costmap updates (informational; only published while the map changes)\n'
hz_line=$(timeout -k 3 12 stdbuf -oL ros2 topic hz -w 3 /navigation/global_costmap/costmap_updates 2>/dev/null \
    | grep -m1 'average rate' || true)
if [ -n "$hz_line" ]; then
    echo "  ok    $hz_line"
else
    echo '  (no updates while standing still -- drive the robot to see them)'
fi

printf '\nThis is a snapshot, not a navigation test. Drive a goal only with the\n'
printf 'stop within reach; see docs/robot-slam-navigation.md.\n'
exit "$failed"
