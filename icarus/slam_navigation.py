"""Run Nav2 on SLAM Toolbox's live map instead of alternating between them.

Innate's mode manager treats mapping and navigation as alternatives: mapping
mode activates slam_toolbox alone, navigation mode activates Nav2 against a
saved map and AMCL. This supervisor keeps the stack in mapping mode -- so
slam_toolbox owns map -> odom and Innate's map saving and memory recording
keep working -- and raises the Nav2 nodes that plan in the map frame on top of
it, so the robot navigates in the map it is still building.
"""

from __future__ import annotations

import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import rclpy
from action_msgs.msg import GoalStatus
from brain_messages.srv import ChangeNavigationMode
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

if TYPE_CHECKING:
    from rclpy.action.client import ClientGoalHandle
    from rclpy.client import Client
    from rclpy.task import Future

# Activation order: bt_navigator last, once the servers its tree calls are up.
NAV_NODES = (
    "navigation/planner_server",
    "controller_server",
    "behavior_server",
    "velocity_smoother",
    "bt_navigator",
)

# Each of these owns map -> odom or a stand-in /map; slam_toolbox is the only
# owner while mapping, so an active one here means the stack is in a mode this
# supervisor must not fight.
CONFLICTING_NODES = (
    "navigation_amcl",
    "navigation_map_server",
    "null_map_node",
    "mapfree/planner_server",
)

# Innate keeps these out of CLEANUP: Zenoh/costmap teardown crashes them
# (mode_manager.skip_cleanup_nodes). Stand them down to INACTIVE only.
NO_CLEANUP = frozenset({"controller_server", "navigation/planner_server"})

UNCONFIGURED = State.PRIMARY_STATE_UNCONFIGURED
INACTIVE = State.PRIMARY_STATE_INACTIVE
ACTIVE = State.PRIMARY_STATE_ACTIVE

TRANSITIONS = {
    (UNCONFIGURED, INACTIVE): Transition.TRANSITION_CONFIGURE,
    (UNCONFIGURED, ACTIVE): Transition.TRANSITION_CONFIGURE,
    (INACTIVE, ACTIVE): Transition.TRANSITION_ACTIVATE,
    (INACTIVE, UNCONFIGURED): Transition.TRANSITION_CLEANUP,
    (ACTIVE, INACTIVE): Transition.TRANSITION_DEACTIVATE,
    (ACTIVE, UNCONFIGURED): Transition.TRANSITION_DEACTIVATE,
}

STATE_NAMES = {
    State.PRIMARY_STATE_UNKNOWN: "UNKNOWN",
    UNCONFIGURED: "UNCONFIGURED",
    INACTIVE: "INACTIVE",
    ACTIVE: "ACTIVE",
    State.PRIMARY_STATE_FINALIZED: "FINALIZED",
}


class SlamNavigation(Node):
    def __init__(self) -> None:
        super().__init__("icarus_slam_navigation")
        defaults = {
            "enter_mapping_mode": True,
            "relay_goals": True,
            "goal_topic": "/goal_pose",
            "startup_timeout": 120.0,
            "watchdog_period": 5.0,
            "service_timeout": 20.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.group = ReentrantCallbackGroup()
        self.done = threading.Event()
        self.stopping = threading.Event()
        self.exit_code = 0
        self.mode: str | None = None
        self.ready = False
        self.map_seen = False
        self.goal: ClientGoalHandle | None = None
        self._client_cache: dict[str, Client] = {}
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mode_client = self.create_client(
            ChangeNavigationMode, "/nav/change_mode", callback_group=self.group
        )
        self.create_subscription(
            String,
            "/nav/current_mode",
            self.receive_mode,
            10,
            callback_group=self.group,
        )
        self.create_subscription(
            OccupancyGrid, "/map", self.receive_map, latched, callback_group=self.group
        )
        self.status = self.create_publisher(
            String, "/icarus/slam_navigation/status", latched
        )
        self.navigator = ActionClient(
            self, NavigateToPose, "/navigate_to_pose", callback_group=self.group
        )
        if self.value("relay_goals"):
            self.create_subscription(
                PoseStamped,
                self.value("goal_topic"),
                self.relay_goal,
                10,
                callback_group=self.group,
            )

    def value(self, name: str) -> Any:
        return self.get_parameter(name).value

    def report(self, state: str) -> None:
        self.status.publish(String(data=state))

    def receive_mode(self, msg: String) -> None:
        self.mode = msg.data

    def receive_map(self, msg: OccupancyGrid) -> None:
        if msg.info.width > 0 and msg.info.height > 0:
            self.map_seen = True

    def client(self, node: str, service: str, kind: type) -> Client:
        key = f"/{node}/{service}"
        if key not in self._client_cache:
            self._client_cache[key] = self.create_client(kind, key, callback_group=self.group)
        return self._client_cache[key]

    def call(self, client: Client, request: Any, timeout: float) -> Any:
        """Blocking call for the worker thread; the executor serves the response."""
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        future = client.call_async(request)
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not future.done():
            future.cancel()
            return None
        return future.result()

    def state_of(self, node: str, timeout: float = 5.0) -> int | None:
        response = self.call(
            self.client(node, "get_state", GetState), GetState.Request(), timeout
        )
        return None if response is None else response.current_state.id

    def transition(self, node: str, transition_id: int) -> bool:
        request = ChangeState.Request()
        request.transition = Transition(id=transition_id)
        response = self.call(
            self.client(node, "change_state", ChangeState),
            request,
            self.value("service_timeout"),
        )
        return response is not None and response.success

    def drive(self, node: str, target: int) -> bool:
        """Step a lifecycle node to target, waiting out transitional states."""
        for _ in range(8):
            state = self.state_of(node)
            if state == target:
                return True
            if state is None:
                self.get_logger().error(f"{node} did not answer /get_state")
                return False
            step = TRANSITIONS.get((state, target))
            if step is None:
                time.sleep(0.5)
                continue
            self.transition(node, step)
        state = self.state_of(node)
        if state != target:
            found = STATE_NAMES.get(state, state)
            self.get_logger().error(f"{node} is {found}, not {STATE_NAMES[target]}")
        return state == target

    def enter_mapping_mode(self, deadline: float) -> str:
        if self.mode != "mapping" and not self.value("enter_mapping_mode"):
            return f"Navigation mode is {self.mode!r}; select mapping in the app first"
        if self.mode != "mapping":
            self.get_logger().info(f"Switching from {self.mode!r} to mapping mode")
            response = self.call(
                self.mode_client,
                ChangeNavigationMode.Request(mode="mapping"),
                max(5.0, deadline - time.monotonic()),
            )
            if response is None:
                return "/nav/change_mode did not answer; is the mode manager healthy?"
            if not response.success:
                return f"Innate refused the mapping mode switch: {response.message}"
        while self.mode != "mapping" and time.monotonic() < deadline:
            time.sleep(0.2)
        if self.mode == "mapping":
            return ""
        return "Mode manager never reported mapping mode"

    def wait_for_slam(self, deadline: float) -> str:
        error = "slam_toolbox never reported ACTIVE"
        while time.monotonic() < deadline:
            if self.state_of("slam_toolbox") != ACTIVE:
                error = "slam_toolbox is not ACTIVE; mapping did not start"
            elif not self.map_seen:
                error = "No /map from slam_toolbox; check /scan and the lidar"
            else:
                try:
                    self.buffer.lookup_transform("map", "odom", Time())
                    return ""
                except TransformException:
                    error = "slam_toolbox is not publishing map -> odom"
            time.sleep(0.5)
        return error

    def conflicts(self) -> list[str]:
        return [n for n in CONFLICTING_NODES if self.state_of(n, 2.0) == ACTIVE]

    def raise_nav_nodes(self) -> list[str]:
        for node in NAV_NODES:
            self.drive(node, INACTIVE)
        return [node for node in NAV_NODES if not self.drive(node, ACTIVE)]

    def lower_nav_nodes(self) -> None:
        """Back to the shape stock mapping mode leaves behind."""
        for node in reversed(NAV_NODES):
            target = INACTIVE if node in NO_CLEANUP else UNCONFIGURED
            self.drive(node, target)

    def fail(self, reason: str) -> bool:
        self.get_logger().error(reason)
        self.report(f"failed: {reason}")
        return False

    def start(self) -> bool:
        self.report("starting")
        deadline = time.monotonic() + self.value("startup_timeout")
        if not self.mode_client.wait_for_service(timeout_sec=10.0):
            return self.fail(
                "No /nav/change_mode service; start Innate's navigation stack first"
            )
        while self.mode is None and time.monotonic() < deadline:
            time.sleep(0.2)
        error = self.enter_mapping_mode(deadline) or self.wait_for_slam(deadline)
        if error:
            return self.fail(error)
        blockers = self.conflicts()
        if blockers:
            return self.fail(
                f"{', '.join(blockers)} still ACTIVE; two owners of map -> odom. "
                "Re-enter mapping mode from the app and retry"
            )
        failures = self.raise_nav_nodes()
        if failures:
            self.lower_nav_nodes()
            return self.fail(f"Nav2 did not activate: {', '.join(failures)}")
        self.get_logger().info(
            "SLAM navigation active: Nav2 is planning on slam_toolbox's live map"
        )
        self.ready = True
        self.report("active")
        return True

    def supervise(self) -> bool:
        """Hold the Nav2 nodes up. False means the mode changed under us."""
        period = self.value("watchdog_period")
        next_check = time.monotonic() + period
        while not self.stopping.is_set():
            if time.monotonic() >= next_check:
                next_check = time.monotonic() + period
                if self.mode != "mapping":
                    self.ready = False
                    self.get_logger().warning(
                        f"Navigation mode changed to {self.mode!r}; "
                        "leaving Nav2 to the mode manager"
                    )
                    self.report(f"released: mode changed to {self.mode}")
                    return False
                degraded = [n for n in NAV_NODES if self.state_of(n, 2.0) != ACTIVE]
                if not degraded:
                    self.report("active")
                    continue
                self.get_logger().warning(f"Restoring {', '.join(degraded)}")
                self.report("degraded: " + ", ".join(degraded))
                for node in degraded:
                    self.drive(node, ACTIVE)
            self.stopping.wait(0.2)
        return True

    def release(self) -> None:
        """Leave the stack as stock mapping mode would have it."""
        self.ready = False
        if self.mode != "mapping":
            return
        self.get_logger().info("Standing Nav2 down; mapping continues")
        self.lower_nav_nodes()
        self.report("released")

    def run(self) -> None:
        try:
            if not self.start():
                self.exit_code = 1
                return
            if self.supervise():
                self.release()
        finally:
            self.done.set()

    def relay_goal(self, pose: PoseStamped) -> None:
        if not self.ready:
            self.get_logger().error("Dropping goal: SLAM navigation is not up yet")
            return
        if not self.navigator.server_is_ready():
            self.get_logger().error("/navigate_to_pose has no server; is Nav2 up?")
            return
        goal = NavigateToPose.Goal()
        goal.pose = pose
        if not goal.pose.header.frame_id:
            goal.pose.header.frame_id = "map"
        # A zero stamp means "latest" to TF. Foxglove and RViz stamp with wall
        # time, which no sim-time node can transform.
        goal.pose.header.stamp.sec = 0
        goal.pose.header.stamp.nanosec = 0
        # Innate's router reads behavior_tree as the planner frame and rejects
        # every goal while the mode is "mapping"; "navigation" selects the
        # map-frame planner the live SLAM map feeds.
        goal.behavior_tree = "navigation"
        if self.goal is not None:
            self.goal.cancel_goal_async()
            self.goal = None
        self.navigator.send_goal_async(goal).add_done_callback(self.goal_accepted)

    def goal_accepted(self, future: Future) -> None:
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error("Navigation goal rejected")
            return
        self.goal = handle
        handle.get_result_async().add_done_callback(self.goal_finished)

    def goal_finished(self, future: Future) -> None:
        self.goal = None
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Goal reached")
            return
        self.get_logger().warning(f"Navigation ended with status {status}")


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = SlamNavigation()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    # Every lifecycle call blocks on a response this executor delivers, so all
    # of the supervising runs on its own thread.
    worker = threading.Thread(target=node.run, daemon=True)
    worker.start()
    try:
        while rclpy.ok() and not node.done.is_set():
            executor.spin_once(timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        node.stopping.set()
        deadline = time.monotonic() + 60.0
        while worker.is_alive() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.2)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(node.exit_code)
