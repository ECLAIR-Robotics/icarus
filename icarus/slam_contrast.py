"""Send the same goal twice -- once as a stock client, once as the supervisor does.

While the mode is `mapping`, Innate's navigate_to_pose router reads the goal's
`behavior_tree` field as a planner frame; empty means "use the current mode",
which is `mapping`, and the router aborts. Setting it to "navigation" selects
the map-frame planner that slam_toolbox's live map feeds.

The two results side by side are the whole case for this change, so this runs
both against the same goal, seconds apart, on the running stack.
"""

from __future__ import annotations

import math
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

STATUS = {
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}
RULE = "-" * 68


class Contrast(Node):
    def __init__(self) -> None:
        super().__init__("icarus_slam_contrast")
        self.declare_parameter("timeout", 40.0)
        latched = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map: OccupancyGrid | None = None
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latched)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.client = ActionClient(self, NavigateToPose, "/navigate_to_pose")

    def on_map(self, msg: OccupancyGrid) -> None:
        self.map = msg

    def spin(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def pose(self) -> tuple[float, float] | None:
        try:
            t = self.buffer.lookup_transform("map", "base_link", Time())
        except TransformException:
            return None
        return (t.transform.translation.x, t.transform.translation.y)

    def pick_goal(self, origin: tuple[float, float]) -> tuple[float, float] | None:
        """A mapped-free cell ~1.8 m away, clear of obstacles on every side."""
        m = self.map
        if m is None:
            return None
        w, h, res = m.info.width, m.info.height, m.info.resolution
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        best: tuple[float, float, float] | None = None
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
                if 1.2 < d < 2.5 and (best is None or abs(d - 1.8) < best[0]):
                    best = (abs(d - 1.8), x, y)
        return None if best is None else (best[1], best[2])

    def send(self, goal: tuple[float, float], behavior_tree: str) -> str:
        msg = NavigateToPose.Goal()
        msg.pose = PoseStamped()
        msg.pose.header.frame_id = "map"
        msg.pose.pose.position.x = goal[0]
        msg.pose.pose.position.y = goal[1]
        msg.pose.pose.orientation.w = 1.0
        msg.behavior_tree = behavior_tree
        future = self.client.send_goal_async(msg)
        deadline = time.monotonic() + 15.0
        while not future.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        handle = future.result()
        if handle is None or not handle.accepted:
            return "REJECTED"
        result = handle.get_result_async()
        deadline = time.monotonic() + float(self.get_parameter("timeout").value)
        while not result.done() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not result.done():
            handle.cancel_goal_async()
            self.spin(2.0)
            return "STILL DRIVING"
        return STATUS.get(result.result().status, str(result.result().status))


def main() -> None:
    rclpy.init()
    node = Contrast()
    try:
        node.spin(3.0)
        here = node.pose()
        if node.map is None or here is None:
            print("No /map or map -> base_link yet. Is the robot stack up and mapping?")
            sys.exit(1)
        goal = node.pick_goal(here)
        if goal is None:
            print("No mapped free space 1.2-2.5 m away. Drive the robot a little first.")
            sys.exit(1)
        if not node.client.wait_for_server(timeout_sec=10.0):
            print("No /navigate_to_pose action server. Is Innate's nav stack running?")
            sys.exit(1)

        print(f"\n{RULE}")
        print(f"  Robot at ({here[0]:.2f}, {here[1]:.2f})   goal ({goal[0]:.2f}, {goal[1]:.2f})")
        print(f"  Mode is 'mapping' -- the map is still being built.\n{RULE}\n")

        print("A. Plain goal, exactly as the web app or any stock client sends it")
        a = node.send(goal, "")
        print(f"   -> {a}\n")

        node.spin(2.0)

        print("B. The identical goal, with the planner-frame override the supervisor adds")
        b = node.send(goal, "navigation")
        print(f"   -> {b}\n")

        print(RULE)
        if a == "ABORTED" and b in ("SUCCEEDED", "STILL DRIVING"):
            print("  Same goal, same map, seconds apart. Stock clients cannot navigate")
            print("  while mapping; through the supervisor's relay, they can.")
        else:
            print(f"  Unexpected pair (A={a}, B={b}). Check that slam_navigation is active")
            print("  and that the goal lies in observed free space.")
        print(RULE)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
