"""Drive a scripted SLAM-navigation demo so Foxglove has something to show.

Runs alongside slam_navigation: teleops the robot to grow slam_toolbox's map,
then sends goals on /goal_pose that Nav2 plans inside that still-growing map.
Narrates each step on the console so a presenter can follow along.
"""

from __future__ import annotations

import math
import sys
import time
from typing import TYPE_CHECKING

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

if TYPE_CHECKING:
    from collections.abc import Iterator

# (linear m/s, angular rad/s, seconds, what the presenter should point at)
EXPLORE = (
    (0.0, 0.5, 13.0, "Spinning in place - /map fills in all around the robot"),
    (0.2, 0.0, 7.0, "Driving forward - the map extends ahead of the lidar"),
    (0.0, 0.5, 7.0, "Turning - new walls appear on the left"),
    (0.2, 0.0, 7.0, "Driving on - watch the frontier keep moving out"),
    (0.0, -0.5, 7.0, "Turning back"),
    (0.0, 0.5, 13.0, "Second full spin - closing the loop on this room"),
)

BANNER = "=" * 64


class SlamDemo(Node):
    def __init__(self) -> None:
        super().__init__("icarus_slam_demo")
        self.declare_parameter("goals", 2)
        self.declare_parameter("explore", True)
        self.declare_parameter("goal_wait", 40.0)
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.group = ReentrantCallbackGroup()
        self.map: OccupancyGrid | None = None
        self.plan: Path | None = None
        self.supervisor: str | None = None
        self.create_subscription(
            OccupancyGrid, "/map", self.on_map, latched, callback_group=self.group
        )
        self.create_subscription(
            Path, "/navigation/plan", self.on_plan, 10, callback_group=self.group
        )
        self.create_subscription(
            String,
            "/icarus/slam_navigation/status",
            self.on_status,
            latched,
            callback_group=self.group,
        )
        self.cmd = self.create_publisher(Twist, "/cmd_vel_teleop", 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

    def on_map(self, msg: OccupancyGrid) -> None:
        self.map = msg

    def on_plan(self, msg: Path) -> None:
        self.plan = msg

    def on_status(self, msg: String) -> None:
        self.supervisor = msg.data

    def say(self, text: str) -> None:
        print(f"  {text}", flush=True)

    def pose(self) -> tuple[float, float] | None:
        try:
            t = self.buffer.lookup_transform("map", "base_link", Time())
        except TransformException:
            return None
        return (t.transform.translation.x, t.transform.translation.y)

    def drive(self, linear: float, angular: float) -> None:
        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        self.cmd.publish(twist)

    def halt(self) -> None:
        for _ in range(5):
            self.drive(0.0, 0.0)
            time.sleep(0.05)

    def known_fraction(self) -> float:
        if self.map is None:
            return 0.0
        cells = self.map.data
        return sum(1 for v in cells if v >= 0) / max(1, len(cells))

    def free_goals(self, origin: tuple[float, float]) -> Iterator[tuple[float, float]]:
        """Free cells 1.5-3 m away whose neighbours are also free, nearest first."""
        m = self.map
        if m is None:
            return
        w, h, res = m.info.width, m.info.height, m.info.resolution
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        found: list[tuple[float, float, float]] = []
        for cy in range(3, h - 3, 2):
            for cx in range(3, w - 3, 2):
                if m.data[cy * w + cx] != 0:
                    continue
                if any(
                    m.data[(cy + dy) * w + (cx + dx)] != 0
                    for dy in (-3, 0, 3)
                    for dx in (-3, 0, 3)
                ):
                    continue
                x, y = ox + (cx + 0.5) * res, oy + (cy + 0.5) * res
                d = math.hypot(x - origin[0], y - origin[1])
                if 1.5 < d < 3.0:
                    found.append((d, x, y))
        for _, x, y in sorted(found, key=lambda f: abs(f[0] - 2.2)):
            yield (x, y)

    def send_goal(self, x: float, y: float) -> None:
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.orientation.w = 1.0
        self.goal_pub.publish(goal)


def wait(node: SlamDemo, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while rclpy.ok() and time.monotonic() < deadline:
        time.sleep(0.05)


def explore(node: SlamDemo) -> None:
    print(f"\n{BANNER}\n  PHASE 1 - mapping.  Watch /map in the Foxglove 3D panel.\n{BANNER}")
    for linear, angular, duration, caption in EXPLORE:
        node.say(f"{caption}  [{node.known_fraction():.0%} explored]")
        deadline = time.monotonic() + duration
        while rclpy.ok() and time.monotonic() < deadline:
            node.drive(linear, angular)
            time.sleep(0.1)
        node.halt()
    node.say(f"Mapping done - {node.known_fraction():.0%} of the grid is now known")


def navigate(node: SlamDemo, count: int, goal_wait: float) -> None:
    print(f"\n{BANNER}\n  PHASE 2 - navigating inside the map it just built.\n{BANNER}")
    if node.supervisor != "active":
        node.say(f"WARNING: supervisor status is {node.supervisor!r}, not 'active'.")
        node.say("Start it first:  ros2 launch icarus slam_navigation.launch.py")
    sent = 0
    tried: list[tuple[float, float]] = []
    while sent < count and rclpy.ok():
        here = node.pose()
        if here is None:
            node.say("No map -> base_link transform yet; is SLAM up?")
            return
        target = next(
            (
                g
                for g in node.free_goals(here)
                if all(math.hypot(g[0] - t[0], g[1] - t[1]) > 1.0 for t in tried)
            ),
            None,
        )
        if target is None:
            node.say("No reachable mapped goal left - drive further and retry")
            return
        tried.append(target)
        sent += 1
        node.plan = None
        node.say(f"Goal {sent}/{count}: sending ({target[0]:.2f}, {target[1]:.2f}) on /goal_pose")
        node.send_goal(*target)
        deadline = time.monotonic() + 8.0
        while rclpy.ok() and node.plan is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if node.plan is None:
            node.say("No path on /navigation/plan - goal may be in unknown space")
            continue
        node.say(f"Nav2 planned {len(node.plan.poses)} poses through the live map")
        node.say("Driving - /map keeps growing while it moves")
        wait(node, goal_wait)
        node.say(f"Arrived (or timed out) - {node.known_fraction():.0%} explored")


def main() -> None:
    rclpy.init()
    node = SlamDemo()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    import threading

    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    try:
        wait(node, 3.0)
        if node.map is None:
            print("No /map yet - is the robot stack running and in mapping mode?")
            sys.exit(1)
        if node.get_parameter("explore").value:
            explore(node)
        navigate(
            node,
            int(node.get_parameter("goals").value),
            float(node.get_parameter("goal_wait").value),
        )
        print(f"\n{BANNER}\n  Demo complete.\n{BANNER}")
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.halt()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
