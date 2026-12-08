"""Observe one lying person and send a supervised stand-off goal to Innate Nav2."""

import json
import math
import time
from concurrent.futures import Future as InferenceFuture
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.action.client import ClientGoalHandle
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .lying_position import LyingPosition
from .person_approach_geometry import (
    Point2,
    stand_off_pose,
    target_from_depth,
    transform_point,
)
from .yolo_pose import (
    DEFAULT_WEIGHTS,
    HIPS,
    SHOULDERS,
    SKELETON,
    Box,
    PersonDetection,
    YoloPose,
)

PREFIX = "/icarus/person_approach"
MAX_TARGET_SHIFT_M = 0.35
MAX_APPROACH_M = 2.0
MAX_NAV_SECONDS = 20.0
ARM_SECONDS = 20.0
# Both path following and recovery commands pass through Innate's velocity smoother.
MAX_LINEAR_MPS = 0.18
MAX_ANGULAR_RADPS = 0.45


@dataclass(frozen=True)
class Observation:
    image: Image
    detections: list[PersonDetection]
    matches: int
    optical_point: np.ndarray | None
    stereo_usable: bool
    inference_s: float


class PersonApproach:
    def __init__(self, node: Node) -> None:
        self._node = node
        p = node.declare_parameter
        self._enabled = p(
            "enable_motion", False, ParameterDescriptor(read_only=True)
        ).value
        continuous = p(
            "continuous_motion", False, ParameterDescriptor(read_only=True)
        ).value
        self._continuous = self._enabled and continuous
        self._goal_frame = p("goal_frame", "odom").value
        self._base_frame = p("base_frame", "base_footprint").value
        self._clearance = float(p("stand_off_m", 1.5).value)
        self._fresh_s = float(p("observation_timeout_s", 2.0).value)
        self._required = int(p("stable_frames", 3).value)
        box_threshold = float(p("box_threshold", 0.35).value)
        self._keypoint_threshold = float(p("keypoint_threshold", 0.45).value)
        if not (
            1.5 <= self._clearance <= 3.0
            and 0.25 <= self._fresh_s <= 3.0
            and self._required >= 2
            and 0 < box_threshold < 1
            and 0 < self._keypoint_threshold < 1
        ):
            raise ValueError(
                "Invalid person approach clearance, timeout, frame count or threshold"
            )
        weights = Path(p("weights", str(DEFAULT_WEIGHTS)).value).expanduser()
        device = p("device", "cuda").value
        if device not in ("cpu", "cuda") or (self._enabled and device != "cuda"):
            raise ValueError(
                "Use device:=cuda for motion, or device:=cpu with motion disabled"
            )
        self._detector = YoloPose(
            weights, device, box_threshold, self._keypoint_threshold
        )
        self._bridge = CvBridge()
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, node)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._inference: InferenceFuture[Observation] | None = None
        self._seen_ns = 0
        self._target: Point2 | None = None
        self._stable = 0
        self._saved = LyingPosition()
        self._observation: Observation | None = None
        self._detection_state = "waiting_for_stereo"
        self._nav_state = "disarmed" if self._enabled else "motion_disabled"
        if self._continuous:
            self._nav_state = "continuous_waiting"
        self._arm_until = 0.0
        self._armed_after_ns = 0
        self._nav_until = 0.0
        self._nav_target: Point2 | None = None
        self._active_goal: PoseStamped | None = None
        self._handle: ClientGoalHandle | None = None
        self._cancel_requested = False
        self._cancel_reply: Future | None = None
        self._last_cancel = -math.inf
        self._speed_reply: Future | None = None
        self._speed_request_at = -math.inf
        self._speed_ok_at = -math.inf
        self._stopping = False

        self._status = node.create_publisher(String, f"{PREFIX}/status", 1)
        self._overlay = node.create_publisher(
            Image, f"{PREFIX}/image", qos_profile_sensor_data
        )
        self._proposal = node.create_publisher(
            PoseStamped, f"{PREFIX}/proposed_goal", 1
        )
        self._nav = ActionClient(node, NavigateToPose, "/navigate_to_pose")
        self._speed = node.create_client(
            GetParameters, "/velocity_smoother/get_parameters"
        )
        node.create_service(Trigger, f"{PREFIX}/arm", self._arm)
        node.create_service(Trigger, f"{PREFIX}/stop", self._stop)
        self._rgb = self._subscribe(
            Image, p("image_topic", "/mars/main_camera/left/image_rect_color").value
        )
        self._depth = self._subscribe(
            Image, p("depth_topic", "/mars/main_camera/depth/image_rect_raw").value
        )
        info_topic = p("camera_info_topic", "/mars/main_camera/left/camera_info").value
        self._info = self._subscribe(CameraInfo, info_topic)
        self._sync = message_filters.TimeSynchronizer(
            [self._rgb, self._depth, self._info], 12
        )
        self._sync.registerCallback(self._on_stereo)
        self._timer = node.create_timer(0.1, self._tick)
        node.get_logger().info(
            f"YOLO Pose ready on {device}. Motion state: {self._nav_state}."
        )

    def _subscribe(self, message: type, topic: str) -> message_filters.Subscriber:
        return message_filters.Subscriber(
            self._node, message, topic, qos_profile=qos_profile_sensor_data
        )

    def _fresh(self, stamp_ns: int) -> bool:
        age = (self._node.get_clock().now().nanoseconds - stamp_ns) / 1e9
        return stamp_ns > 0 and 0 <= age <= self._fresh_s

    def _on_stereo(self, image: Image, depth: Image, info: CameraInfo) -> None:
        if self._stopping or self._inference is not None:
            return
        stamp = Time.from_msg(image.header.stamp)
        if stamp.nanoseconds <= self._seen_ns or not self._fresh(stamp.nanoseconds):
            return
        self._seen_ns = stamp.nanoseconds
        self._inference = self._pool.submit(self._infer, image, depth, info)

    def _infer(self, image: Image, depth: Image, info: CameraInfo) -> Observation:
        started = time.monotonic()
        bgr = self._bridge.imgmsg_to_cv2(image, desired_encoding="bgr8")
        detections = self._detector.detect(bgr)
        lying = [person for person in detections if person.posture == "lying"]
        point = None
        aligned = (
            bool(image.header.frame_id)
            and image.header.frame_id == depth.header.frame_id == info.header.frame_id
            and image.width == depth.width == info.width
            and image.height == depth.height == info.height
        )
        stereo_usable = False
        if aligned and depth.encoding in ("16UC1", "32FC1"):
            depth_array = self._bridge.imgmsg_to_cv2(depth)
            scale = 0.001 if depth.encoding == "16UC1" else 1.0
            sample = depth_array[::8, ::8] * scale
            stereo_usable = np.count_nonzero((sample >= 0.25) & (sample <= 5.0)) >= 16
            if stereo_usable and len(lying) == 1:
                point = target_from_depth(
                    depth_array.astype(np.float32) * scale,
                    self._torso_region(lying[0]),
                    np.asarray(info.p).reshape(3, 4),
                    np.asarray(info.r).reshape(3, 3),
                )
        return Observation(
            image,
            detections,
            len(lying),
            point,
            stereo_usable,
            time.monotonic() - started,
        )

    def _torso_region(self, person: PersonDetection) -> Box:
        joints = np.asarray(person.keypoints)
        visible = (joints[SHOULDERS, 2] >= self._keypoint_threshold) & (
            joints[HIPS, 2] >= self._keypoint_threshold
        )
        center = (joints[SHOULDERS, :2][visible] + joints[HIPS, :2][visible]).mean(
            axis=0
        ) / 2
        x, y = map(round, center)
        x0, y0, x1, y1 = person.box
        radius = max(5, min(x1 - x0, y1 - y0) // 7)
        return (
            max(x0, x - radius),
            max(y0, y - radius),
            min(x1, x + radius),
            min(y1, y + radius),
        )

    def _finish_inference(self) -> None:
        if self._inference is None or not self._inference.done():
            return
        future, self._inference = self._inference, None
        try:
            observation = future.result()
        except (CvBridgeError, OSError, RuntimeError, ValueError) as error:
            self._observation = None
            self._lose_target("inference_error")
            self._node.get_logger().error(
                f"Person detection failed: {error}", throttle_duration_sec=5.0
            )
            return

        self._observation = observation
        self._show_detections(observation)
        stamp = Time.from_msg(observation.image.header.stamp)
        if not self._fresh(stamp.nanoseconds):
            self._lose_target("stale_observation")
            return
        if self._arm_until and stamp.nanoseconds <= self._armed_after_ns:
            return
        if self._nav_target is None:
            self._saved.expire(stamp.nanoseconds / 1e9)
            standing = None
            if observation.stereo_usable and len(observation.detections) == 1:
                person = observation.detections[0]
                if person.posture == "not_lying":
                    standing = person.box
            self._saved.observe_standing(standing)
        if observation.matches != 1:
            self._lose_target(
                "multiple_matches" if observation.matches else "no_lying_person"
            )
            return
        if observation.optical_point is None:
            self._lose_target("depth_unavailable")
            return
        try:
            tf = self._tf.lookup_transform(
                self._goal_frame, observation.image.header.frame_id, stamp
            ).transform
        except TransformException:
            self._lose_target("camera_tf_unavailable")
            return

        t, q = tf.translation, tf.rotation
        x, y, z = transform_point(
            observation.optical_point, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w)
        )
        if not all(map(math.isfinite, (x, y, z))):
            self._lose_target("invalid_target")
            return
        if not -0.15 <= z <= 0.65:
            self._lose_target("torso_above_floor" if z > 0.65 else "depth_below_floor")
            return
        new_target = (x, y)
        if (
            self._target is None
            or math.dist(self._target, new_target) > MAX_TARGET_SHIFT_M
        ):
            self._stable = 0
        self._stable = min(self._stable + 1, self._required)
        self._target = new_target
        self._detection_state = (
            "confirmed" if self._stable >= self._required else "confirming"
        )
        if self._nav_target is None and self._stable >= self._required:
            lying_person = next(
                person for person in observation.detections if person.posture == "lying"
            )
            self._saved.save(new_target, lying_person.box, stamp.nanoseconds / 1e9)

    def _show_detections(self, observation: Observation) -> None:
        if self._overlay.get_subscription_count() == 0:
            return
        image = self._bridge.imgmsg_to_cv2(
            observation.image, desired_encoding="bgr8"
        ).copy()
        for detection in observation.detections:
            x0, y0, x1, y1 = detection.box
            color = (0, 180, 255) if detection.posture == "lying" else (140, 220, 140)
            cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), color, 2)
            joints = [
                (round(x), round(y)) if score >= self._keypoint_threshold else None
                for x, y, score in detection.keypoints
            ]
            for start, end in SKELETON:
                if joints[start] is not None and joints[end] is not None:
                    cv2.line(image, joints[start], joints[end], color, 2)
            cv2.putText(
                image,
                f"{detection.posture} {detection.score:.2f}",
                (x0, max(16, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        output = self._bridge.cv2_to_imgmsg(image, encoding="bgr8")
        output.header = observation.image.header
        self._overlay.publish(output)

    def _lose_target(self, reason: str) -> None:
        self._target = None
        self._stable = 0
        self._detection_state = reason

    def _base_position(self) -> Point2 | None:
        try:
            tf = self._tf.lookup_transform(self._goal_frame, self._base_frame, Time())
        except TransformException:
            return None
        if not self._fresh(Time.from_msg(tf.header.stamp).nanoseconds):
            return None
        point = tf.transform.translation
        if not all(map(math.isfinite, (point.x, point.y))):
            return None
        return point.x, point.y

    def _make_goal(self, base: Point2, target: Point2) -> PoseStamped | None:
        pose = stand_off_pose(base, target, self._clearance)
        if pose is None or math.dist(base, pose[:2]) > MAX_APPROACH_M:
            return None
        x, y, yaw = pose
        goal = PoseStamped()
        goal.header.frame_id = self._goal_frame
        goal.header.stamp = self._node.get_clock().now().to_msg()
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.orientation.w = math.cos(yaw / 2)
        return goal

    def _arm(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        if not self._enabled or self._stopping:
            response.message = "Motion is disabled. Launch with enable_motion:=true."
        elif self._nav_target is not None:
            response.message = "A goal is still active or canceling."
        elif self._continuous:
            response.success = True
            response.message = "Continuous motion is already enabled."
        elif not self._slow_profile(time.monotonic()):
            response.message = (
                "Innate's slow velocity smoother limits are not confirmed."
            )
        elif not self._nav.server_is_ready():
            response.message = "Innate NavigateToPose is unavailable."
        else:
            self._lose_target("waiting_for_fresh_confirmation")
            self._saved.clear()
            self._armed_after_ns = self._node.get_clock().now().nanoseconds
            self._arm_until = time.monotonic() + ARM_SECONDS
            self._nav_state = "armed"
            response.success = True
            response.message = (
                "Armed for one approach. Lie down, then stand up within 20 seconds."
            )
        return response

    def _stop(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self.disarm("operator_stop")
        response.success = True
        response.message = "Disarmed. Any active Nav2 goal is being canceled."
        return response

    def disarm(self, reason: str) -> None:
        self._continuous = False
        self._arm_until = 0.0
        self._nav_state = reason
        self._saved.clear()
        if self._nav_target is not None:
            self._cancel_requested = True
            self._cancel_if_possible(time.monotonic())

    def _poll_slow_profile(self, now: float) -> None:
        if self._speed_reply is not None:
            if self._speed_reply.done():
                values = self._speed_reply.result().values
                self._speed_reply = None
                if (
                    len(values) == 2
                    and all(
                        value.type == ParameterType.PARAMETER_DOUBLE_ARRAY
                        for value in values
                    )
                    and self._limits_ok(
                        values[0].double_array_value, values[1].double_array_value
                    )
                ):
                    self._speed_ok_at = now
                else:
                    self._speed_ok_at = -math.inf
            elif now - self._speed_request_at > 1.0:
                self._speed.remove_pending_request(self._speed_reply)
                self._speed_reply = None
        if (
            self._speed_reply is None
            and now - self._speed_request_at >= 0.5
            and self._speed.service_is_ready()
        ):
            self._speed_request_at = now
            self._speed_reply = self._speed.call_async(
                GetParameters.Request(names=["max_velocity", "min_velocity"])
            )

    @staticmethod
    def _limits_ok(maximum: list[float], minimum: list[float]) -> bool:
        return (
            len(maximum) == len(minimum) == 3
            and 0 < maximum[0] <= MAX_LINEAR_MPS
            and -MAX_LINEAR_MPS <= minimum[0] <= 0
            and 0 <= maximum[2] <= MAX_ANGULAR_RADPS
            and -MAX_ANGULAR_RADPS <= minimum[2] <= 0
        )

    def _slow_profile(self, now: float) -> bool:
        return now - self._speed_ok_at <= 1.2

    def _send_goal(self, goal: PoseStamped, target: Point2, now: float) -> None:
        self._arm_until = 0.0
        self._nav_until = now + MAX_NAV_SECONDS
        self._nav_target = target
        self._active_goal = goal
        self._nav_state = "goal_pending"
        self._nav.send_goal_async(NavigateToPose.Goal(pose=goal)).add_done_callback(
            self._on_goal_response
        )

    def _on_goal_response(self, future: Future) -> None:
        handle = future.result()
        if not handle.accepted:
            self._clear_goal("goal_rejected")
            return
        self._handle = handle
        handle.get_result_async().add_done_callback(self._on_nav_result)
        if self._cancel_requested:
            self._cancel_if_possible(time.monotonic())
        else:
            self._nav_state = "approaching"

    def _on_nav_result(self, future: Future) -> None:
        status = future.result().status
        states = {
            GoalStatus.STATUS_SUCCEEDED: "arrived",
            GoalStatus.STATUS_CANCELED: "canceled",
            GoalStatus.STATUS_ABORTED: "nav_aborted",
        }
        self._clear_goal(states.get(status, f"nav_status_{status}"))

    def _clear_goal(self, state: str) -> None:
        if state != "arrived":
            self._continuous = False
        self._nav_state = state
        self._handle = None
        self._nav_target = None
        self._active_goal = None
        self._saved.clear()
        self._cancel_requested = False
        self._cancel_reply = None
        self._last_cancel = -math.inf

    def _cancel_if_possible(self, now: float) -> None:
        if self._handle is None:
            return
        if self._cancel_reply is not None:
            if self._cancel_reply.done():
                if self._cancel_reply.result().goals_canceling:
                    return
            elif now - self._last_cancel < 1.0:
                return
            self._cancel_reply = None
            self._node.get_logger().warn(
                "Nav2 cancel was unconfirmed; retrying.", throttle_duration_sec=2.0
            )
        if now - self._last_cancel >= 0.5:
            self._last_cancel = now
            self._cancel_reply = self._handle.cancel_goal_async()

    def _tick(self) -> None:
        now = time.monotonic()
        if self._enabled:
            self._poll_slow_profile(now)
        self._finish_inference()
        observation = self._observation
        fresh = observation is not None and self._fresh(
            Time.from_msg(observation.image.header.stamp).nanoseconds
        )
        stereo_usable = fresh and observation is not None and observation.stereo_usable
        if observation is not None and not fresh:
            self._lose_target("stale_observation")

        goal = self._active_goal
        if self._nav_target is not None:
            self._monitor_goal(
                self._nav_target, self._base_position(), stereo_usable, now
            )
        else:
            if self._arm_until and now >= self._arm_until:
                self.disarm("arm_expired")
            self._saved.expire(self._node.get_clock().now().nanoseconds / 1e9)
            target = self._saved.target
            if stereo_usable and self._saved.ready and target is not None:
                base = self._base_position()
                if base is not None:
                    goal = self._make_goal(base, target)
            if self._continuous or self._arm_until:
                if (
                    goal is not None
                    and self._slow_profile(now)
                    and self._nav.server_is_ready()
                ):
                    self._send_goal(goal, target, now)
                elif self._continuous and self._saved.ready:
                    # A ready detection must not queue a move while navigation inputs are unavailable.
                    self._saved.clear()

        if self._cancel_requested:
            goal = None
        if goal is not None:
            self._proposal.publish(goal)

        self._status.publish(
            String(
                data=json.dumps(
                    {
                        "detection": self._detection_state,
                        "motion": self._nav_state,
                        "continuous_motion_active": self._continuous,
                        "stable_frames": self._stable,
                        "inference_ms": round(observation.inference_s * 1000)
                        if observation
                        else None,
                        "boxes": [
                            {
                                "box": person.box,
                                "score": person.score,
                                "posture": person.posture,
                            }
                            for person in observation.detections
                        ]
                        if observation
                        else [],
                        "target_xy_m": self._target,
                        "saved_lying_xy_m": self._nav_target or self._saved.target,
                        "ready_to_approach_saved_position": self._saved.ready,
                        "frame": self._goal_frame,
                        "proposed_goal_xy_m": [
                            goal.pose.position.x,
                            goal.pose.position.y,
                        ]
                        if goal
                        else None,
                        "slow_profile_confirmed": self._slow_profile(now),
                    }
                )
            )
        )

    def _monitor_goal(
        self, target: Point2, base: Point2 | None, stereo_usable: bool, now: float
    ) -> None:
        if self._cancel_requested:
            self._cancel_if_possible(now)
        elif not self._slow_profile(now):
            self.disarm("slow_profile_lost")
        elif now >= self._nav_until:
            self.disarm("approach_timeout")
        elif not stereo_usable or base is None:
            self.disarm("stereo_or_tf_lost")
        elif math.dist(base, target) < self._clearance - 0.15:
            self.disarm("stand_off_guard")

    def close(self) -> None:
        self._stopping = True
        self._timer.cancel()
        self.disarm("shutdown")
        deadline = time.monotonic() + 3.0
        while (
            rclpy.ok() and self._nav_target is not None and time.monotonic() < deadline
        ):
            self._cancel_if_possible(time.monotonic())
            rclpy.spin_once(self._node, timeout_sec=0.1)
        if self._nav_target is not None:
            self._node.get_logger().error(
                "Nav2 stop was unconfirmed. Use the robot Stop control."
            )
        self._pool.shutdown(wait=False, cancel_futures=True)
