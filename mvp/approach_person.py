"""Scan for lying people and optionally approach them using MARS Nav2."""

import argparse
import json
import math
import signal
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from xml.etree import ElementTree

import cv2
import message_filters
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from brain_messages.srv import ChangeNavigationMode
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future as RosFuture
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Int32, String
from tf2_geometry_msgs import do_transform_point, do_transform_pose_stamped
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "person_detection"))
from detect_lying import LyingPoseDetector, WEIGHTS
from detect_lying_video import torso_depth_sample
from mjpeg_stream import MjpegStream
from ros_camera import MARS_COLOR_TOPIC, MARS_DEPTH_TOPIC, decode_depth

CAMERA_INFO_TOPIC = "/mars/main_camera/left/camera_info"
NAV_ACTION = "/internal_navigate_to_pose"
CHANGE_MODE_SERVICE = "/nav/change_mode"
GOAL_FRAME = "odom"
BASE_FRAME = "base_footprint"
OBSERVATION_TIMEOUT_S = 3.5
TARGET_TOLERANCE_M = 0.50
CONFIRMATION_FRAMES = 2
CONFIRMATION_GAP_S = 2.5
MAX_APPROACH_M = 4.5
APPROACH_TIMEOUT_S = 25.0
MAPFREE_SWITCH_TIMEOUT_S = 45.0
SEARCH_STEP_RAD = math.radians(12.0)
SEARCH_TIMEOUT_S = 4.0
SEARCH_PAUSE_S = 0.75
TARGET_REARM_S = 3.0
DEFAULT_CLEARANCE_M = 0.05
MIN_CLEARANCE_M = 0.05
HEAD_ANGLE_DEG = -5
HEAD_SETTLE_TIMEOUT_S = 6.0
# Innate's costmap footprint extends 0.25 m forward of the base origin.
FRONT_OVERHANG_M = 0.25
ACTIVE_GOAL_STATES = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING)
LOCALIZED_STATES = ("localized", "localized_low_confidence")


class Motion(Enum):
    SEARCH = "search"
    APPROACH = "approach"


@dataclass
class CameraObservation:
    stamp_ns: int
    jpeg: bytes | None
    distances_m: list[float | None]
    points: list[PointStamped]


def prepare_navigation_trees(source: Path, output_dir: Path) -> dict[str, Path]:
    paths = {}
    for mode, goal_checker in (("mapfree", "goal_checker_precise"), ("navigation", "goal_checker")):
        tree = ElementTree.parse(source)
        pipeline = tree.find(".//PipelineSequence[@name='NavigateWithReplanning']")
        if pipeline is None:
            raise ValueError("Innate's navigation tree is missing NavigateWithReplanning")
        head = pipeline.find(".//SetHeadPosition")
        planner = pipeline.find(".//PlannerSelector")
        checker = pipeline.find(".//GoalCheckerSelector")
        compute_recovery = pipeline.find(".//RecoveryNode[@name='ComputePathToPose']")
        follow_path = pipeline.find(".//FollowPath")
        if head is None or planner is None or checker is None or compute_recovery is None or follow_path is None:
            raise ValueError("Innate's navigation tree is missing an expected navigation node")
        switch = compute_recovery.find("Switch")
        compute_path = switch.find(f"ComputePathToPose[@name='{mode}']") if switch is not None else None
        if switch is None or compute_path is None:
            raise ValueError(f"Innate's navigation tree is missing the {mode} planner")

        # The public router normally selects these per mode. The internal action also accepts a custom tree.
        pipeline.remove(planner)
        pipeline.remove(checker)
        index = list(compute_recovery).index(switch)
        compute_recovery.remove(switch)
        compute_recovery.insert(index, compute_path)
        follow_path.set("goal_checker_id", goal_checker)
        head.set("position", str(HEAD_ANGLE_DEG))
        # This short approach should stop on failure instead of spinning or backing away to recover.
        for parent in tree.iter():
            for child in list(parent):
                if child.tag in ("Spin", "BackUp"):
                    parent.remove(child)
        path = output_dir / f"approach_{mode}.xml"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        paths[mode] = path
    # In SLAM Toolbox `mapping` mode (managed by icarus_slam_navigation), Nav2's `navigation`
    # planner plans directly on the live /map without switching Innate into saved-map or mapfree mode.
    paths["mapping"] = paths["navigation"]

    stock_tree = ElementTree.parse(source)
    spin = stock_tree.find(".//Spin")
    if spin is None:
        spin = ElementTree.Element("Spin")
    root = ElementTree.Element("root", {**stock_tree.getroot().attrib, "main_tree_to_execute": "PersonSearch"})
    search_tree = ElementTree.SubElement(root, "BehaviorTree", ID="PersonSearch")
    spin.set("spin_dist", str(SEARCH_STEP_RAD))
    spin.set("time_allowance", str(SEARCH_TIMEOUT_S))
    spin.set("is_recovery", "false")
    search_tree.append(spin)
    paths["search"] = output_dir / "person_search.xml"
    ElementTree.ElementTree(root).write(paths["search"], encoding="utf-8", xml_declaration=True)
    return paths


def optical_point(
    sample: tuple[float, float, float], info: CameraInfo
) -> Point | None:
    u, v, depth = sample
    projection = np.asarray(info.p).reshape(3, 4)
    rotation = np.asarray(info.r).reshape(3, 3)
    if not (
        np.isfinite(projection).all() and np.isfinite(rotation).all()
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
        and projection[0, 0] > 0 and projection[1, 1] > 0 and 0.25 <= depth <= 5.0
    ):
        return None
    try:
        rectified = np.linalg.solve(
            projection[:, :3], depth * np.array([u, v, 1.0]) - projection[:, 3]
        )
    except np.linalg.LinAlgError:
        return None
    # Innate uses the original optical frame ID for rectified images.
    xyz = rotation.T @ rectified
    return Point(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])) if np.isfinite(xyz).all() else None


def stand_off_goal(base: Point, target: Point, clearance: float) -> PoseStamped | None:
    dx, dy = target.x - base.x, target.y - base.y
    distance = math.hypot(dx, dy)
    base_offset = clearance + FRONT_OVERHANG_M
    if not base_offset + 0.1 < distance <= base_offset + MAX_APPROACH_M:
        return None
    scale = (distance - base_offset) / distance
    yaw = math.atan2(dy, dx)
    goal = PoseStamped()
    goal.header.frame_id = GOAL_FRAME
    goal.pose.position = Point(x=base.x + scale * dx, y=base.y + scale * dy)
    goal.pose.orientation.z = math.sin(yaw / 2)
    goal.pose.orientation.w = math.cos(yaw / 2)
    return goal


class PersonApproach(Node):
    def __init__(
        self, detector: LyingPoseDetector, clearance: float, stream: MjpegStream,
        navigation_trees: dict[str, Path] | None = None,
    ) -> None:
        super().__init__("icarus_mvp_person_approach")
        self._detector = detector
        self._clearance = clearance
        self._stream = stream
        self._navigation_trees = navigation_trees or {}
        self._nav_mode: str | None = None
        self._localization: str | None = None
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self)
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._inference: Future[CameraObservation | None] | None = None
        self._seen_ns = 0
        self._observed_ns = 0
        self._last_sync_at = monotonic()
        self._last_valid_ns = 0
        self._anchor: Point | None = None
        self._confirmations = 0
        self._confirmed_target: Point | None = None
        self._target_detail = "Looking for a lying person"
        self._last_motion: str | None = None
        self._visible_target: Point | None = None
        self._handled_target: Point | None = None
        self._handled_seen_at = 0.0
        self._hold_search = False
        self._next_search_at = 0.0
        self._detection_sound: Thread | None = None
        self._closing = False
        self._shutdown_code = 0
        self.exit_code: int | None = None

        self._nav = ActionClient(self, NavigateToPose, NAV_ACTION) if navigation_trees else None
        self._mode_client = self.create_client(ChangeNavigationMode, CHANGE_MODE_SERVICE) if navigation_trees else None
        self._mapfree_future: RosFuture | None = None
        self._mapfree_deadline = 0.0
        self._mapfree_attempted = False
        self._mapfree_error: str | None = None
        self._nav_idle = True
        self._nav_ready_at: float | None = None
        self._motion: Motion | None = None
        self._goal_response: RosFuture | None = None
        self._handle: ClientGoalHandle | None = None
        self._result: RosFuture | None = None
        self._committed_target: Point | None = None
        self._nav_deadline = 0.0
        self._cancel_deadline = 0.0
        self._stopped_at_stand_off = False
        self._cancel_response: RosFuture | None = None
        self._last_cancel = 0.0
        self._cancel_acknowledged = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        if navigation_trees:
            self.create_subscription(
                GoalStatusArray, f"{NAV_ACTION}/_action/status", self._nav_status, latched,
            )
            self.create_subscription(String, "/nav/current_mode", self._on_nav_mode, 10)
            self.create_subscription(String, "/icarus/slam_navigation/status", self._on_slam_status, latched)
            self.create_subscription(String, "/localization/status", self._on_localization, latched)

        self._head_pub = self.create_publisher(Int32, "/mars/head/set_position", 10)
        self.create_subscription(String, "/mars/head/current_position", self._on_head_position, latched)
        self._head_limits: tuple[float, float] | None = None
        self._head_command_at = 0.0
        self._head_setup_deadline = monotonic() + HEAD_SETTLE_TIMEOUT_S
        self._head_ready_ns = 0

        self._xyz = self.create_publisher(PointStamped, "/icarus/mvp/person_xyz", 10)
        self._proposal = self.create_publisher(PoseStamped, "/icarus/mvp/approach_goal", 10)
        subscriptions = [
            message_filters.Subscriber(self, msg_type, topic, qos_profile=qos_profile_sensor_data)
            for msg_type, topic in (
                (CompressedImage, MARS_COLOR_TOPIC), (Image, MARS_DEPTH_TOPIC),
                (CameraInfo, CAMERA_INFO_TOPIC),
            )
        ]
        self._sync = message_filters.TimeSynchronizer(subscriptions, 12)
        self._sync.registerCallback(self._on_stereo)
        subscriptions[0].registerCallback(self._on_color)
        self.create_timer(0.1, self._tick)

    def _nav_status(self, message: GoalStatusArray) -> None:
        self._nav_idle = not any(status.status in ACTIVE_GOAL_STATES for status in message.status_list)

    def _on_nav_mode(self, message: String) -> None:
        if self._nav_mode is not None and self._nav_mode != message.data and self._motion is not None:
            self.request_stop("Innate navigation mode changed")
        self._nav_mode = message.data

    def _on_slam_status(self, message: String) -> None:
        # /nav/current_mode is VOLATILE, so if approach_person starts after mapping mode is already
        # active, infer `mapping` from icarus_slam_navigation's latched `active` status.
        if self._nav_mode is None and message.data.strip() == "active":
            self._nav_mode = "mapping"
            self.get_logger().info("Detected active icarus_slam_navigation; using SLAM Toolbox mapping mode.")

    def _effective_clearance(self) -> float:
        return max(self._clearance, 0.45) if self._nav_mode == "mapping" else self._clearance

    def _on_localization(self, message: String) -> None:
        self._localization = message.data
        if self._nav_mode == "navigation" and self._localization in LOCALIZED_STATES and not self._mapfree_deadline:
            self._mapfree_attempted = False
            self._mapfree_error = None
        if (
            self._nav_mode == "navigation" and self._localization not in LOCALIZED_STATES
            and self._motion is Motion.APPROACH
        ):
            self.request_stop(f"Innate lost map localization ({message.data})")

    def _on_head_position(self, message: String) -> None:
        if self._head_ready_ns:
            return
        try:
            state = json.loads(message.data)
            current = float(state["current_position"])
            low, high = float(state["min_angle"]), float(state["max_angle"])
        except (ValueError, TypeError, KeyError):
            return
        if not all(map(math.isfinite, (current, low, high))) or low >= high:
            return
        self._head_limits = (low, high)
        if self._head_command_at and abs(current - HEAD_ANGLE_DEG) <= 1.0:
            self._head_ready_ns = self.get_clock().now().nanoseconds
            self.get_logger().info(f"Head positioned at {current:.1f} degrees")

    def _set_startup_head(self) -> None:
        now = monotonic()
        if now >= self._head_setup_deadline:
            self.get_logger().error("Could not confirm the head reached its startup angle")
            self.exit_code = 1
            return
        if self._head_limits is None or not self._head_pub.get_subscription_count():
            return
        low, high = self._head_limits
        if not low <= HEAD_ANGLE_DEG <= high:
            self.get_logger().error(f"Startup head angle is outside the servo range [{low:.1f}, {high:.1f}]")
            self.exit_code = 1
        elif now - self._head_command_at >= 1.0:
            self._head_pub.publish(Int32(data=HEAD_ANGLE_DEG))
            self._head_command_at = now

    def _fresh(self, stamp_ns: int, max_age_s: float = OBSERVATION_TIMEOUT_S) -> bool:
        return stamp_ns > 0 and 0 <= self.get_clock().now().nanoseconds - stamp_ns <= max_age_s * 1e9

    def _on_stereo(self, color: CompressedImage, depth: Image, info: CameraInfo) -> None:
        self._last_sync_at = monotonic()
        self._queue_image(color, depth, info)

    def _on_color(self, color: CompressedImage) -> None:
        if monotonic() - self._last_sync_at >= 0.25:
            self._queue_image(color, None, None)

    def _queue_image(self, color: CompressedImage, depth: Image | None, info: CameraInfo | None) -> None:
        if self._closing or self.exit_code is not None or self._inference is not None:
            return
        stamp_ns = Time.from_msg(color.header.stamp).nanoseconds
        if not self._fresh(stamp_ns) or stamp_ns <= self._seen_ns:
            return
        self._seen_ns = stamp_ns
        self._inference = self._worker.submit(self._locate, color, depth, info, stamp_ns)

    def _locate(
        self, color: CompressedImage, depth: Image | None, info: CameraInfo | None, stamp_ns: int,
    ) -> CameraObservation | None:
        if not color.data:
            return None
        frame = cv2.imdecode(np.frombuffer(color.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        meters = None
        if (
            depth is not None and info is not None and color.header.frame_id
            and color.header.frame_id == depth.header.frame_id == info.header.frame_id
            and frame.shape[:2] == (depth.height, depth.width) == (info.height, info.width)
        ):
            meters = decode_depth(depth)

        distances: list[float | None] = []
        points: list[PointStamped] = []
        for number, (box, pose) in enumerate(self._detector.detect(frame), start=1):
            sample = torso_depth_sample(meters, box, pose) if meters is not None else None
            distance = sample[2] if sample is not None else None
            distances.append(distance)
            if sample is not None and info is not None:
                point = optical_point(sample, info)
                if point is not None:
                    points.append(PointStamped(header=color.header, point=point))
            x1, y1, x2, y2 = box.round().astype(int).tolist()
            green = (0, 220, 0)
            label = f"{number}. Lying down" + (f" {distance:.2f} m" if distance is not None else "")
            cv2.rectangle(frame, (x1, y1), (x2, y2), green, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, green, 2, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return CameraObservation(stamp_ns, jpeg.tobytes() if ok else None, distances, points)

    def _base_position(self) -> Point | None:
        try:
            tf = self._tf.lookup_transform(GOAL_FRAME, BASE_FRAME, Time())
        except TransformException:
            return None
        t = tf.transform.translation
        if not self._fresh(Time.from_msg(tf.header.stamp).nanoseconds) or not all(map(math.isfinite, (t.x, t.y, t.z))):
            return None
        return Point(x=t.x, y=t.y, z=t.z)

    def _handle_observation(self, observation: CameraObservation) -> None:
        self._visible_target = None
        self._confirmed_target = None
        target_recent = self._fresh(self._last_valid_ns, CONFIRMATION_GAP_S)
        self._hold_search = bool(observation.distances_m) or target_recent
        self._target_detail = "Looking for a lying person"
        if not observation.points:
            if not target_recent:
                self._confirmations = 0
            if observation.distances_m:
                self._target_detail = "Lying person visible; waiting for a valid stereo position"
            elif target_recent:
                self._target_detail = "Waiting for the target to reappear"
            return
        stamp = Time.from_msg(observation.points[0].header.stamp)
        try:
            tf = self._tf.lookup_transform(GOAL_FRAME, observation.points[0].header.frame_id, stamp)
        except TransformException as error:
            self._confirmations = 0
            self._target_detail = "Waiting for the camera-to-odom transform"
            self.get_logger().warn(f"Camera transform unavailable: {error}", throttle_duration_sec=3.0)
            return
        targets = []
        for optical in observation.points:
            world = do_transform_point(optical, tf)
            world.header.stamp = optical.header.stamp
            point = world.point
            if all(map(math.isfinite, (point.x, point.y, point.z))):
                targets.append(world)
        if not targets:
            self._confirmations = 0
            self._target_detail = "The detected target position is invalid"
            return
        base = self._base_position()
        if base is not None:
            targets.sort(key=lambda world: math.hypot(world.point.x - base.x, world.point.y - base.y))
        world = targets[0]
        target = world.point
        goal = None
        self._target_detail = "Waiting for a fresh robot base pose"
        now = monotonic()
        handled = self._handled_target
        if handled is not None and now - self._handled_seen_at >= TARGET_REARM_S:
            self._handled_target = handled = None
        if handled is not None and any(not self._shifted(item.point, handled) for item in targets):
            self._handled_seen_at = now
        if base is not None:
            self._hold_search = False
            self._target_detail = "Lying person visible outside the approach height or distance limits"
            for item in targets:
                point = item.point
                if handled is not None and not self._shifted(point, handled):
                    self._target_detail = "The last target is still visible; scanning for another person"
                    continue
                if not -0.15 <= point.z - base.z <= 0.65:
                    continue
                goal = stand_off_goal(base, point, self._effective_clearance())
                if goal is not None:
                    world, target = item, point
                    self._hold_search = True
                    break
        self._visible_target = target
        self._xyz.publish(world)
        self.get_logger().info(
            f"Person in {GOAL_FRAME}: x={target.x:.2f}, y={target.y:.2f}, z={target.z:.2f} m",
            throttle_duration_sec=1.0,
        )

        if goal is None:
            self._confirmations = 0
            return
        if self._motion is Motion.SEARCH:
            self.request_stop("Pausing the scan to confirm a target")
        if self._anchor is None or self._shifted(self._anchor, target) or not self._fresh(self._last_valid_ns):
            self._anchor = target
            self._confirmations = 0
        self._last_valid_ns = stamp.nanoseconds
        self._confirmations += 1
        if self._confirmations < CONFIRMATION_FRAMES:
            self._target_detail = f"Confirming target ({self._confirmations}/{CONFIRMATION_FRAMES})"
            return
        self._target_detail = "Target confirmed"
        self._confirmed_target = target
        goal.header.stamp = self.get_clock().now().to_msg()
        self._proposal.publish(goal)
        if self._nav is None:
            if self._detection_sound is None:
                self._start_detection_sound()
            self.get_logger().info(
                f"Proposed stand-off goal: x={goal.pose.position.x:.2f}, y={goal.pose.position.y:.2f} m",
                throttle_duration_sec=1.0,
            )

    @staticmethod
    def _shifted(first: Point, second: Point) -> bool:
        return math.hypot(first.x - second.x, first.y - second.y) > TARGET_TOLERANCE_M

    def _motion_blocker(self, motion: Motion) -> str | None:
        if self._nav is None:
            return "Observation mode. Start with --drive to enable motion."
        if self._mapfree_deadline:
            return "Switching Innate to Map-Free mode"
        if self._nav_mode not in ("mapping", "mapfree", "navigation"):
            return "Waiting for Innate navigation mode" if self._nav_mode is None else (
                f"Innate is in {self._nav_mode} mode. Select mapping (SLAM Toolbox), map-free, or saved-map navigation."
            )
        if self._nav_ready_at is None or monotonic() - self._nav_ready_at < 1.0:
            return "Waiting for the Nav2 action server"
        if not self._nav_idle:
            return "Waiting for the active Nav2 goal to finish"
        if motion is Motion.APPROACH and self._nav_mode == "navigation" and self._localization not in LOCALIZED_STATES:
            if self._localization == "lost":
                if self._mapfree_error is not None:
                    return self._mapfree_error
                if not self._mapfree_attempted:
                    if self._mode_client is None or not self._mode_client.service_is_ready():
                        return "Waiting for Innate's navigation mode service"
                    return "Saved-map localization lost; ready to request Map-Free mode"
            return f"Waiting for saved-map localization ({self._localization or 'no status yet'})"
        return None

    def _request_mapfree(self) -> None:
        client = self._mode_client
        if self._mapfree_attempted or client is None or not client.service_is_ready():
            return
        self._mapfree_attempted = True
        self._mapfree_deadline = monotonic() + MAPFREE_SWITCH_TIMEOUT_S
        self._mapfree_future = client.call_async(ChangeNavigationMode.Request(mode="mapfree"))
        self.get_logger().info("Saved-map localization lost. Requesting Innate Map-Free mode.")

    def _poll_mapfree(self) -> None:
        if not self._mapfree_deadline:
            return
        future = self._mapfree_future
        if future is not None and future.done():
            self._mapfree_future = None
            if future.cancelled() or future.exception() is not None:
                self._mapfree_error = "Could not confirm the Map-Free mode request"
            else:
                response = future.result()
                if not response.success:
                    self._mapfree_error = f"Innate rejected Map-Free mode: {response.message}"
        if self._mapfree_error is None and self._mapfree_future is None and self._nav_mode == "mapfree":
            self._mapfree_deadline = 0.0
            self._nav_ready_at = None
            self._confirmed_target = None
            self._observed_ns = 0
            self._last_valid_ns = 0
            self._confirmations = 0
            self._anchor = None
            self.get_logger().info("Innate is in Map-Free mode. Reconfirming the target before approach.")
            return
        if self._mapfree_error is None and monotonic() >= self._mapfree_deadline:
            self._mapfree_error = "Timed out waiting for Innate to confirm Map-Free mode"
        if self._mapfree_error is not None:
            self._mapfree_deadline = 0.0
            if self._mapfree_future is not None:
                self._mapfree_future.cancel()
                self._mapfree_future = None
            self.get_logger().warn(self._mapfree_error)

    def _motion_detail(self) -> str:
        if self._closing:
            return "Stopping"
        if self._cancel_deadline:
            return "Waiting for Nav2 to stop the current motion"
        if self._motion is not None:
            action = "search turn" if self._motion is Motion.SEARCH else "approach"
            return f"Waiting for Nav2 to accept the {action}" if self._handle is None else (
                "Scanning in place" if self._motion is Motion.SEARCH else "Approaching the selected target"
            )
        motion = Motion.APPROACH if self._confirmed_target is not None else Motion.SEARCH
        blocker = self._motion_blocker(motion)
        if blocker is not None:
            return blocker
        if not self._head_ready_ns:
            return "Waiting for the camera head to settle"
        if not self._fresh(self._observed_ns):
            return "Waiting for a fresh camera frame"
        if self._base_position() is None:
            return "Waiting for a fresh robot base pose"
        return self._target_detail

    def _start_motion(self, motion: Motion, goal: PoseStamped, tree: Path, timeout: float) -> None:
        if self._nav is None or self._motion is not None:
            raise RuntimeError("Cannot start overlapping navigation actions")
        self._goal_response = self._nav.send_goal_async(NavigateToPose.Goal(pose=goal, behavior_tree=str(tree)))
        self._motion = motion
        self._nav_deadline = monotonic() + timeout

    def _tick(self) -> None:
        self._step()
        target = self._committed_target if self._motion is Motion.APPROACH else self._visible_target
        if self._motion is not Motion.APPROACH and not self._fresh(self._observed_ns):
            target = None
        base = self._base_position() if target is not None else None
        self._stream.update_approach({
            "state": "Approach" if self._motion is Motion.APPROACH else "Detection",
            "motion_detail": self._motion_detail(),
            "last_motion": self._last_motion,
            "target_xyz": None if target is None else (target.x, target.y, target.z),
            "distance_m": None if target is None or base is None else math.hypot(target.x - base.x, target.y - base.y),
        })

    def _step(self) -> None:
        if self.exit_code is not None:
            return
        self._poll_nav()
        if self.exit_code is not None or self._closing:
            return
        self._poll_mapfree()
        if self._nav is not None and self._nav.server_is_ready():
            if self._nav_ready_at is None:
                self._nav_ready_at = monotonic()
        else:
            self._nav_ready_at = None
        if not self._head_ready_ns:
            self._set_startup_head()
        if self._inference is not None and self._inference.done():
            inference, self._inference = self._inference, None
            try:
                observation = inference.result()
            except (RuntimeError, ValueError, OSError, cv2.error) as error:
                self.get_logger().error(f"Inference failed: {error}")
                self.request_stop("Stopping after an inference failure", exit_code=1)
                return
            if observation is not None and self._fresh(observation.stamp_ns):
                if observation.jpeg is not None:
                    self._stream.publish(observation.jpeg, observation.distances_m)
                if self._head_ready_ns and observation.stamp_ns > self._head_ready_ns:
                    self._observed_ns = observation.stamp_ns
                    if self._motion is not Motion.APPROACH:
                        self._handle_observation(observation)
            else:
                self._confirmations = 0
                self._confirmed_target = None
        if self._cancel_deadline:
            return
        if self._motion is Motion.APPROACH and self._committed_target is not None:
            self._monitor_approach(self._committed_target)
        elif self._motion is Motion.SEARCH:
            if self._hold_search:
                self.request_stop("Pausing the scan for a detection")
            elif not self._fresh(self._observed_ns) or self._base_position() is None:
                self.request_stop("Camera or base pose became stale during search")
            elif monotonic() >= self._nav_deadline:
                self.request_stop("Search turn timed out")
        elif self._confirmed_target is not None:
            if self._fresh(self._last_valid_ns):
                self._dispatch_approach(self._confirmed_target)
            else:
                self._confirmed_target = None
        elif (
            not self._hold_search and self._fresh(self._observed_ns) and self._motion_blocker(Motion.SEARCH) is None
            and monotonic() >= self._next_search_at
        ):
            base = self._base_position()
            if base is not None:
                goal = PoseStamped()
                goal.header.frame_id = GOAL_FRAME
                goal.header.stamp = self.get_clock().now().to_msg()
                goal.pose.position = base
                goal.pose.orientation.w = 1.0
                self._start_motion(Motion.SEARCH, goal, self._navigation_trees["search"], SEARCH_TIMEOUT_S + 2.0)

    def _dispatch_approach(self, target: Point) -> None:
        if self._nav_mode is None:
            return
        base = self._base_position()
        if base is None:
            return
        clearance = self._effective_clearance()
        goal = stand_off_goal(base, target, clearance)
        if goal is None:
            return
        if self._motion_blocker(Motion.APPROACH) is not None:
            if (
                self._nav_mode == "navigation" and self._localization == "lost"
                and self._motion_blocker(Motion.SEARCH) is None
            ):
                self._request_mapfree()
            return
        goal.header.stamp = self.get_clock().now().to_msg()
        if self._nav_mode == "mapping":
            # Transform odom-frame approach goal into SLAM Toolbox's live `map` frame with stamp=0.
            try:
                tf = self._tf.lookup_transform("map", goal.header.frame_id, Time())
                goal = do_transform_pose_stamped(goal, tf)
                goal.header.frame_id = "map"
                goal.header.stamp.sec = 0
                goal.header.stamp.nanosec = 0
            except TransformException as error:
                self.get_logger().warn(f"Could not transform approach goal to map frame ({error}); sending in {goal.header.frame_id}")
        self._start_motion(Motion.APPROACH, goal, self._navigation_trees[self._nav_mode], APPROACH_TIMEOUT_S)
        self._committed_target = target
        self._confirmed_target = None
        self._start_detection_sound()
        self.get_logger().info(
            f"Sent {self._nav_mode} goal ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f}) "
            f"in {GOAL_FRAME} with {self._clearance:.2f} m stand-off"
        )

    def _monitor_approach(self, target: Point) -> None:
        if monotonic() >= self._nav_deadline:
            self.request_stop("Approach timed out")
            return
        base = self._base_position()
        if base is None:
            self.request_stop("Robot base transform became unavailable or stale")
        elif math.hypot(target.x - base.x, target.y - base.y) <= self._effective_clearance() + FRONT_OVERHANG_M:
            self.request_stop("Robot reached the stand-off limit", at_stand_off=True)

    def _poll_nav(self) -> None:
        if self._goal_response is not None and self._goal_response.done():
            response, self._goal_response = self._goal_response, None
            if response.cancelled() or response.exception() is not None:
                self.request_stop("Nav2 goal acceptance could not be confirmed")
                return
            handle = response.result()
            if not handle.accepted:
                action = "search turn" if self._motion is Motion.SEARCH else "approach"
                self._last_motion = f"Nav2 rejected the {action}"
                self.get_logger().warn("Innate Nav2 rejected the goal")
                self._finish_motion(retry_delay=2.0)
                return
            self._handle = handle
            self._result = handle.get_result_async()
        if self._result is not None and self._result.done():
            response, self._result = self._result, None
            if response.cancelled() or response.exception() is not None:
                self.request_stop("Nav2 result could not be verified")
                return
            result = response.result()
            reached_goal = result.status == GoalStatus.STATUS_SUCCEEDED and not self._cancel_deadline
            stopped_at_limit = self._stopped_at_stand_off and result.status in (
                GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED,
            )
            if reached_goal or stopped_at_limit:
                self._last_motion = None
                if self._motion is Motion.APPROACH:
                    self.get_logger().info("Robot stopped at the stand-off goal; resuming detection")
            elif result.status == GoalStatus.STATUS_CANCELED:
                self.get_logger().info("Nav2 confirmed the motion was canceled")
                if not self._cancel_deadline:
                    self._closing = True
            elif result.status == GoalStatus.STATUS_ABORTED:
                action = "search turn" if self._motion is Motion.SEARCH else "approach"
                self._last_motion = f"Nav2 aborted the {action}"
                self.get_logger().warn(f"{self._last_motion}. Check its planner or behavior server logs.")
            else:
                self.get_logger().warn(f"Nav2 finished with action status {result.status}")
            self._finish_motion(retry_delay=2.0 if result.status == GoalStatus.STATUS_ABORTED else SEARCH_PAUSE_S)
            return
        if not self._cancel_deadline:
            return
        now = monotonic()
        if now >= self._cancel_deadline:
            self.get_logger().error("Nav2 stop unconfirmed. Use the robot's Stop control.")
            self.exit_code = 1
            return
        if self._cancel_response is not None and self._cancel_response.done():
            response, self._cancel_response = self._cancel_response, None
            if not response.cancelled() and response.exception() is None:
                self._cancel_acknowledged = bool(response.result().goals_canceling)
        if self._handle is not None and not self._cancel_acknowledged and now - self._last_cancel >= 1.0:
            self._cancel_response = self._handle.cancel_goal_async()
            self._last_cancel = now

    def _finish_motion(self, retry_delay: float) -> None:
        now = monotonic()
        if self._motion is Motion.APPROACH:
            self._handled_target = self._committed_target
            self._handled_seen_at = now
            self._visible_target = None
            self._confirmed_target = None
            self._hold_search = False
            self._observed_ns = 0
            self._confirmations = 0
            self._anchor = None
        self._motion = None
        self._committed_target = None
        self._goal_response = None
        self._result = None
        self._handle = None
        self._cancel_deadline = 0.0
        self._cancel_response = None
        self._cancel_acknowledged = False
        self._last_cancel = 0.0
        self._stopped_at_stand_off = False
        self._next_search_at = now + retry_delay
        if self._closing:
            self.exit_code = self._shutdown_code

    def _start_detection_sound(self) -> None:
        if self._detection_sound is None or not self._detection_sound.is_alive():
            self._detection_sound = Thread(target=self._play_detection_sound, name="steam-train-alert")
            self._detection_sound.start()

    def _play_detection_sound(self) -> None:
        try:
            from mars_control.accel_voices import build_voice

            sample_rate = 48000
            voice = build_voice("steam_train", sample_rate)
            voice.trigger_startup()
            voice.set_drive(speed=0.8, throttle=0.8)
            block_size = 512
            blocks = math.ceil(1.5 * sample_rate / block_size)
            samples = np.concatenate([voice.render(block_size) for _ in range(blocks)])
            fade_frames = sample_rate // 10
            samples[-fade_frames:] *= np.linspace(1.0, 0.0, fade_frames)
            pcm = (samples * 32767).astype("<i2").tobytes()
            subprocess.run(
                ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1"],
                input=pcm, check=True, timeout=5,
            )
        except (ImportError, OSError, subprocess.SubprocessError) as error:
            self.get_logger().warn(f"Could not play the steam-train alert: {error}")

    def request_stop(self, reason: str, *, at_stand_off: bool = False, exit_code: int | None = None) -> None:
        if exit_code is not None:
            self._closing = True
            self._shutdown_code = exit_code
        if self.exit_code is not None or self._cancel_deadline:
            return
        self.get_logger().warn(reason)
        if self._motion is not None:
            self._stopped_at_stand_off = at_stand_off
            self._cancel_deadline = monotonic() + 5.0
        elif self._closing:
            self.exit_code = self._shutdown_code

    def close(self) -> None:
        self.request_stop("Stopping the approach script", exit_code=self._shutdown_code)
        while self.exit_code is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
        self._worker.shutdown(wait=False, cancel_futures=True)
        if self._detection_sound is not None:
            self._detection_sound.join()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", action="store_true", help="Enable search turns and person approaches")
    parser.add_argument(
        "--stand-off", type=float, default=DEFAULT_CLEARANCE_M,
        help=f"Clearance from the front of the base to the torso in meters (default: {DEFAULT_CLEARANCE_M})",
    )
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stream-port", type=int, default=8766, help="Annotated video HTTP port (default: 8766)")
    parser.add_argument("--stream-host", default="127.0.0.1", help="HTTP listen address (default: 127.0.0.1)")
    args = parser.parse_args()
    if not math.isfinite(args.stand_off) or args.stand_off < MIN_CLEARANCE_M or args.imgsz <= 0:
        parser.error(f"Use a stand-off of at least {MIN_CLEARANCE_M} m and a positive image size")
    if not 1 <= args.stream_port <= 65535:
        parser.error("--stream-port must be between 1 and 65535")
    try:
        detector = LyingPoseDetector(args.weights, args.imgsz, require_cuda=args.drive)
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")

    stopping = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with TemporaryDirectory(prefix="icarus-approach-") as temp_dir:
        trees = None
        if args.drive:
            try:
                nav_config = Path(get_package_share_directory("mars_nav")) / "config"
                trees = prepare_navigation_trees(nav_config / "nav_to_pose.xml", Path(temp_dir))
            except (PackageNotFoundError, OSError, ValueError, ElementTree.ParseError) as error:
                parser.exit(1, f"Could not prepare Innate's navigation tree: {error}\n")

        try:
            stream = MjpegStream(args.stream_port, host=args.stream_host, stereo=True)
        except OSError as error:
            parser.exit(1, f"Could not bind stream to {args.stream_host}:{args.stream_port}: {error}\n")
        with closing(stream):
            print(f"Approach dashboard listening on {args.stream_host}:{stream.port}", flush=True)
            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            try:
                node = PersonApproach(detector, args.stand_off, stream, trees)
                try:
                    mode = "Search and approach enabled" if args.drive else "Observation only"
                    node.get_logger().info(f"{mode}. Setting the head to {HEAD_ANGLE_DEG} degrees.")
                    while rclpy.ok() and not stopping and node.exit_code is None:
                        rclpy.spin_once(node, timeout_sec=0.1)
                finally:
                    try:
                        node.close()
                    finally:
                        node.destroy_node()
                return node.exit_code if node.exit_code is not None else 1
            finally:
                rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
