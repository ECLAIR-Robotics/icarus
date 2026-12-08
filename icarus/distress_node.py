"""Finds a person lying on the floor in the head camera, locates them, and (optionally) sends the
RL nav policy to them.

Inputs:  a grayscale or colour image (default: the rectified mono8 left image), the stereo depth
         image (16UC1 mm or 32FC1 m, possibly at a lower resolution), the camera's CameraInfo,
         TF (camera frame -> base_link and -> target_frame), and /icarus/rl_nav/status.
Model:   icarus/distress/prior.py: frozen OWL-ViT scoring every patch against text prompts.
Outputs: /icarus/distress/detections  std_msgs/String JSON: boxes, scores, the located target
         /icarus/distress/target      geometry_msgs/PointStamped: near surface of the best
                                      confident detection, in target_frame (odom by default)
         /icarus/distress/prior       std_msgs/Float32MultiArray: the policy's prior vector,
                                      prior_bins angular bins then their max (distress_env.py)
         /icarus/distress/debug_image sensor_msgs/Image with boxes drawn, only while subscribed
         /icarus/rl_nav/goal          when `approach` is true: a point `standoff` metres short of
                                      the target, re-sent when the target moves or a run ends
         /mars/head/set_position      std_msgs/Int32 degrees: holds the head at `head_angle_deg`
                                      (the training sim's pitch, 15 = up; 0 = level) while `hold_head` is on.
                                      Nav2's behaviour tree also commands the head (-15 deg) while
                                      it navigates, so don't run both.

Range comes from the depth image when it has enough valid pixels in the box (innate-os clamps
stereo depth to 2 m); beyond that the box's bottom edge is intersected with the floor plane,
which at a 26 cm camera height is coarse (tens of percent at 4 m) but improves as the robot
closes in and depth takes over. Bearing is accurate either way.

The lidar sits 17 cm above the floor, so it may only just see a person lying down: the goal is
placed short of the near surface that depth measured, not of the box centre.
"""

import json
import math
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray, Int32, String
from tf2_ros import Buffer, TransformException, TransformListener

GOAL_TOPIC = "/icarus/rl_nav/goal"
RL_NAV_STATUS_TOPIC = "/icarus/rl_nav/status"
RL_NAV_BUSY = ("driving", "dry_run")
HEAD_SET_TOPIC = "/mars/head/set_position"
HEAD_STATE_TOPIC = "/mars/head/current_position"
HEAD_TOLERANCE_DEG = 2.0
DEPTH_MAX_AGE_S = 0.2  # depth frame must be this close in time to the image
MIN_DEPTH_PIXELS = 15
BOX_SHRINK = 0.15  # ignore this fraction of the box on each side when reading depth


def _stamp(msg_stamp) -> float:
    return msg_stamp.sec + msg_stamp.nanosec * 1e-9


def _rotation(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _decode_image(msg: Image) -> np.ndarray:
    """mono8 -> (H, W); rgb8/bgr8/rgba8/bgra8 -> (H, W, 3) RGB."""
    channels = {"mono8": 1, "8UC1": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding)
    if channels is None:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    image = rows[:, : msg.width * channels].reshape(msg.height, msg.width, channels)
    if channels == 1:
        return image[..., 0]
    if msg.encoding.startswith("bgr"):
        return image[..., 2::-1]
    return image[..., :3]


def _decode_depth(msg: Image) -> np.ndarray:
    """Metres, NaN where invalid."""
    if msg.encoding in ("16UC1", "mono16"):
        raw = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        depth = raw.astype(np.float32) / 1000.0
    elif msg.encoding == "32FC1":
        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width].copy()
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    depth[~np.isfinite(depth) | (depth <= 0.0)] = np.nan
    return depth


def _draw_box(image: np.ndarray, box: tuple[float, ...], value: int | tuple[int, int, int], width: int = 2) -> None:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (round(v) for v in box)
    x0, x1 = np.clip([x0, x1], 0, w - 1)
    y0, y1 = np.clip([y0, y1], 0, h - 1)
    image[y0 : y0 + width, x0:x1] = value
    image[max(y1 - width, 0) : y1, x0:x1] = value
    image[y0:y1, x0 : x0 + width] = value
    image[y0:y1, max(x1 - width, 0) : x1] = value


class DistressNode(Node):
    def __init__(self) -> None:
        super().__init__("distress")
        p = self.declare_parameter
        image_topic = p("image_topic", "/mars/main_camera/left/image_rect").value
        depth_topic = p("depth_topic", "/mars/main_camera/depth/image_rect_raw").value
        info_topic = p("camera_info_topic", "/mars/main_camera/left/camera_info").value
        rate_hz = p("rate_hz", 3.0).value
        model_id = p("model_id", "google/owlvit-base-patch32").value
        positive = p("positive_prompts", [""]).value
        negative = p("negative_prompts", [""]).value
        score_lo = p("score_low", 0.1).value
        score_hi = p("score_high", 0.35).value
        self._threshold = p("score_threshold", 0.4).value
        self._min_aspect = p("min_aspect", 1.5).value
        self._max_top_height = p("max_top_height", 0.6).value
        device = p("device", "").value or None
        half = p("half", True).value
        self._target_frame = p("target_frame", "odom").value
        self._base_frame = p("base_frame", "base_link").value
        self._floor_z = p("floor_z", 0.0).value  # floor height in base_frame
        self._depth_percentile = p("depth_percentile", 20.0).value
        self._max_range = p("max_range", 8.0).value
        self._bins = p("prior_bins", 16).value
        self._fov_half = p("prior_fov_half", 1.0).value
        self._approach = p("approach", False).value
        self._standoff = p("standoff", 0.5).value
        self._arrive_tolerance = p("arrive_tolerance", 0.3).value
        self._retarget = p("retarget_distance", 0.4).value
        self._confirm = p("confirm_frames", 2).value
        self._max_goal = p("max_goal_distance", 4.5).value
        self._lost_after = p("lost_after_s", 10.0).value
        self._smoothing = p("target_smoothing", 0.5).value
        self._head_angle = p("head_angle_deg", 15).value
        hold_head = p("hold_head", True).value

        from icarus.distress import prior as prior_mod  # torch + transformers: slow import, only here

        self._prior_mod = prior_mod
        kwargs = {"score_range": (score_lo, score_hi), "score_threshold": self._threshold, "half": half, "device": device}
        if any(positive):
            kwargs["positive"] = tuple(t for t in positive if t)
        if any(negative):
            kwargs["negative"] = tuple(t for t in negative if t)
        self.get_logger().info(f"Loading {model_id} ...")
        self._prior = prior_mod.DistressPrior(model_id, **kwargs)
        self.get_logger().info(f"Prompts: +{list(self._prior.positive)} -{list(self._prior.negative)} on {self._prior.device}")

        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._lock = threading.Lock()
        self._image: Image | None = None
        self._depth: Image | None = None
        self._info: CameraInfo | None = None
        self._last_image_stamp: float | None = None
        self._rl_state = "idle"
        self._target: np.ndarray | None = None  # smoothed, target_frame
        self._target_seen = 0.0
        self._hits = 0
        self._last_goal: np.ndarray | None = None
        self._last_goal_time = 0.0
        self._arrived = False
        self._head_actual: float | None = None

        sensors = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data, callback_group=sensors)
        self.create_subscription(Image, depth_topic, self._on_depth, qos_profile_sensor_data, callback_group=sensors)
        self.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data, callback_group=sensors)
        self.create_subscription(String, RL_NAV_STATUS_TOPIC, self._on_rl_status, 10, callback_group=sensors)
        self.create_subscription(String, HEAD_STATE_TOPIC, self._on_head_state, 10, callback_group=sensors)
        self._head_pub = self.create_publisher(Int32, HEAD_SET_TOPIC, 10)
        if hold_head:
            # Re-asserted, not sent once: other innate-os components move the head too.
            self._hold_head()
            self.create_timer(1.0, self._hold_head, callback_group=sensors)
        self._det_pub = self.create_publisher(String, "/icarus/distress/detections", 10)
        self._target_pub = self.create_publisher(PointStamped, "/icarus/distress/target", 10)
        self._prior_pub = self.create_publisher(Float32MultiArray, "/icarus/distress/prior", 10)
        self._debug_pub = self.create_publisher(Image, "/icarus/distress/debug_image", 1)
        self._goal_pub = self.create_publisher(PoseStamped, GOAL_TOPIC, 10)
        self.create_timer(1.0 / rate_hz, self._tick, callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info(
            f"Distress detector on {image_topic} at {rate_hz:.1f} Hz; approach {'ON' if self._approach else 'off'}"
        )

    # --- inputs -----------------------------------------------------------------------------

    def _on_image(self, msg: Image) -> None:
        with self._lock:
            self._image = msg

    def _on_depth(self, msg: Image) -> None:
        with self._lock:
            self._depth = msg

    def _on_info(self, msg: CameraInfo) -> None:
        with self._lock:
            self._info = msg

    def _on_rl_status(self, msg: String) -> None:
        try:
            self._rl_state = json.loads(msg.data).get("state", "idle")
        except json.JSONDecodeError:
            pass

    def _on_head_state(self, msg: String) -> None:
        try:
            self._head_actual = float(json.loads(msg.data)["current_position"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return
        if abs(self._head_actual - self._head_angle) > HEAD_TOLERANCE_DEG:
            self.get_logger().warn(
                f"Head at {self._head_actual:.1f} deg, holding {self._head_angle} deg: the camera does not match the sim",
                throttle_duration_sec=5.0,
            )

    def _hold_head(self) -> None:
        self._head_pub.publish(Int32(data=int(self._head_angle)))

    # --- detection --------------------------------------------------------------------------

    def _tick(self) -> None:
        with self._lock:
            image_msg, depth_msg, info = self._image, self._depth, self._info
        if image_msg is None or info is None:
            return
        stamp = _stamp(image_msg.header.stamp)
        if stamp == self._last_image_stamp:
            return
        self._last_image_stamp = stamp
        try:
            image = _decode_image(image_msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=10.0)
            return

        intrinsics = self._intrinsics(info, image.shape[1], image.shape[0])
        fx, _, cx, _ = intrinsics
        camera_frame = image_msg.header.frame_id or info.header.frame_id
        start = time.perf_counter()
        result = self._prior(image)
        infer_ms = (time.perf_counter() - start) * 1000.0
        depth = None
        if result.detections and depth_msg is not None and abs(_stamp(depth_msg.header.stamp) - stamp) < DEPTH_MAX_AGE_S:
            depth = _decode_depth(depth_msg)

        accepted, entries = [], []
        for det in result.detections:
            top = None
            if det.aspect < self._min_aspect and depth is not None:
                top = self._top_height(det.box, image.shape, depth, intrinsics, camera_frame, stamp)
            ok = self._prior_mod.posture_ok(det, self._min_aspect, top, self._max_top_height)
            if ok:
                accepted.append(det)
            entries.append(
                {"box": [round(v, 1) for v in det.box], "score": round(det.score, 3), "raw": round(det.raw, 3),
                 "aspect": round(det.aspect, 2), "top_height": None if top is None else round(top, 2), "accepted": ok}
            )  # fmt: skip
        bins = self._prior_mod.angular_bins(accepted, fx, cx, self._bins, self._fov_half)
        self._prior_pub.publish(Float32MultiArray(data=[*map(float, bins), float(bins.max())]))

        report: dict = {
            "stamp": stamp,
            "infer_ms": round(infer_ms, 1),
            "detections": entries,
            "max_patch_score": round(float(result.patch_score.max()), 3),
        }
        best = accepted[0] if accepted else None
        located = None
        if best is not None:
            located = self._locate(best.box, image.shape, depth, intrinsics, camera_frame, stamp)
        if located is not None:
            point, method, rng = located
            report["target"] = {"xyz": [round(float(v), 3) for v in point], "frame": self._target_frame, "method": method, "range": round(rng, 2)}
            self._update_target(point, stamp)
        self._maybe_send_goal()
        report["head_deg"] = self._head_actual
        report["approach"] = {"enabled": self._approach, "arrived": self._arrived, "hits": self._hits, "rl_nav": self._rl_state}
        self._det_pub.publish(String(data=json.dumps(report, separators=(",", ":"))))
        if self._debug_pub.get_subscription_count() > 0:
            self._publish_debug(image_msg, image, result, accepted)

    def _intrinsics(self, info: CameraInfo, width: int, height: int) -> tuple[float, float, float, float]:
        """Rectified images use P; scaled if the image is not at the calibrated resolution."""
        P, K = info.p, info.k
        fx, fy, cx, cy = (P[0], P[5], P[2], P[6]) if P[0] > 0 else (K[0], K[4], K[2], K[5])
        sx = width / info.width if info.width else 1.0
        sy = height / info.height if info.height else 1.0
        return fx * sx, fy * sy, cx * sx, cy * sy

    def _locate(
        self,
        box: tuple[float, ...],
        shape: tuple[int, ...],
        depth: np.ndarray | None,
        intrinsics: tuple[float, float, float, float],
        camera_frame: str,
        stamp: float,
    ) -> tuple[np.ndarray, str, float] | None:
        """Near surface of the person in target_frame, how it was ranged, and the range."""
        fx, fy, cx, cy = intrinsics
        x0, y0, x1, y1 = box
        u = (x0 + x1) / 2
        camera_to_target = self._lookup(self._target_frame, camera_frame, stamp)
        if camera_to_target is None:
            return None

        z = self._box_depth(box, shape, depth)
        if z is not None:
            v = (y0 + y1) / 2
            point_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0]) * z
            return self._apply(camera_to_target, point_cam), "depth", float(np.linalg.norm(point_cam))

        # Beyond depth range: where the bottom of the box meets the floor.
        camera_to_base = self._lookup(self._base_frame, camera_frame, stamp)
        if camera_to_base is None:
            return None
        rot, trans = camera_to_base
        ray_base = rot @ np.array([(u - cx) / fx, (y1 - cy) / fy, 1.0])
        if ray_base[2] >= -1e-3:
            return None  # the box's bottom is at or above the horizon: no floor intersection
        t = (self._floor_z - trans[2]) / ray_base[2]
        point_cam = np.array([(u - cx) / fx, (y1 - cy) / fy, 1.0]) * t
        rng = float(np.linalg.norm(point_cam))
        if rng > self._max_range:
            return None
        return self._apply(camera_to_target, point_cam), "floor", rng

    def _box_depth(self, box: tuple[float, ...], shape: tuple[int, ...], depth: np.ndarray | None) -> float | None:
        """Near-surface depth (m) inside the box, or None if too few pixels are valid."""
        if depth is None:
            return None
        x0, y0, x1, y1 = box
        sx, sy = depth.shape[1] / shape[1], depth.shape[0] / shape[0]
        dx, dy = (x1 - x0) * BOX_SHRINK, (y1 - y0) * BOX_SHRINK
        patch = depth[int((y0 + dy) * sy) : int(np.ceil((y1 - dy) * sy)), int((x0 + dx) * sx) : int(np.ceil((x1 - dx) * sx))]
        valid = patch[np.isfinite(patch)]
        return float(np.percentile(valid, self._depth_percentile)) if valid.size >= MIN_DEPTH_PIXELS else None

    def _top_height(
        self, box: tuple[float, ...], shape: tuple[int, ...], depth: np.ndarray, intrinsics: tuple[float, float, float, float], camera_frame: str, stamp: float
    ) -> float | None:
        """Height (m) above the floor of the box's top edge, at the box's depth."""
        z = self._box_depth(box, shape, depth)
        camera_to_base = self._lookup(self._base_frame, camera_frame, stamp)
        if z is None or camera_to_base is None:
            return None
        fx, fy, cx, cy = intrinsics
        top = np.array([((box[0] + box[2]) / 2 - cx) / fx, (box[1] - cy) / fy, 1.0]) * z
        return float(self._apply(camera_to_base, top)[2] - self._floor_z)

    def _lookup(self, target: str, source: str, stamp: float) -> tuple[np.ndarray, np.ndarray] | None:
        for at in (Time(nanoseconds=int(stamp * 1e9)), Time()):
            try:
                t = self._tf.lookup_transform(target, source, at).transform
            except TransformException:
                continue
            return _rotation(t.rotation), np.array([t.translation.x, t.translation.y, t.translation.z])
        self.get_logger().warn(f"No TF {source} -> {target}", throttle_duration_sec=5.0)
        return None

    @staticmethod
    def _apply(transform: tuple[np.ndarray, np.ndarray], point: np.ndarray) -> np.ndarray:
        rot, trans = transform
        return rot @ point + trans

    # --- approach ---------------------------------------------------------------------------

    def _update_target(self, point: np.ndarray, stamp: float) -> None:
        now = time.monotonic()
        if self._target is None or now - self._target_seen > self._lost_after:
            self._target, self._hits = point.copy(), 1
        else:
            self._target = self._smoothing * self._target + (1 - self._smoothing) * point
            self._hits += 1
        self._target_seen = now
        msg = PointStamped()
        msg.header.stamp = Time(nanoseconds=int(stamp * 1e9)).to_msg()
        msg.header.frame_id = self._target_frame
        msg.point.x, msg.point.y, msg.point.z = (float(v) for v in self._target)
        self._target_pub.publish(msg)

    def _maybe_send_goal(self) -> None:
        if not self._approach or self._target is None or self._hits < self._confirm:
            return
        now = time.monotonic()
        if now - self._target_seen > self._lost_after:
            return  # lost: let rl_nav finish the last goal rather than chase a stale estimate
        robot = self._lookup(self._target_frame, self._base_frame, 0.0)
        if robot is None:
            return
        offset = self._target[:2] - robot[1][:2]
        distance = float(np.linalg.norm(offset))
        self._arrived = distance < self._standoff + self._arrive_tolerance
        if self._arrived:
            return
        direction = offset / distance
        travel = min(distance - self._standoff, self._max_goal)
        goal = robot[1][:2] + direction * travel
        moved = self._last_goal is None or np.linalg.norm(goal - self._last_goal) > self._retarget
        idle = self._rl_state not in RL_NAV_BUSY and now - self._last_goal_time > 2.0
        if not (moved or idle):
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._target_frame
        msg.pose.position.x, msg.pose.position.y = float(goal[0]), float(goal[1])
        yaw = math.atan2(direction[1], direction[0])
        msg.pose.orientation.z, msg.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self._goal_pub.publish(msg)
        self._last_goal, self._last_goal_time = goal, now
        self.get_logger().info(f"Approach goal ({goal[0]:.2f}, {goal[1]:.2f}) in {self._target_frame}, person {distance:.2f} m away")

    # --- debug ------------------------------------------------------------------------------

    def _publish_debug(self, msg: Image, image: np.ndarray, result, accepted: list) -> None:
        """Red: accepted as lying; yellow: above the score threshold but rejected on posture."""
        canvas = np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image.copy()
        for det in result.detections:
            _draw_box(canvas, det.box, (255, 40, 40) if det in accepted else (255, 200, 0))
        out = Image()
        out.header = msg.header
        out.height, out.width = canvas.shape[:2]
        out.encoding = "rgb8"
        out.step = out.width * 3
        out.data = np.ascontiguousarray(canvas, dtype=np.uint8).tobytes()
        self._debug_pub.publish(out)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DistressNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
