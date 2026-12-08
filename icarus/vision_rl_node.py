"""Runs the vision distress policy (mjwarp/vision_env.py) on the robot and serves its web UI.

Inputs:  rectified left image, /scan, /odom, head position.
Output:  Twist on /cmd_vel_skills (teleop still overrides it), only while a run is active.
         Head held at the training pitch (15 deg up) for as long as the node runs.
Model:   `model_dir` holds policy.npz, vision_pca.npz, vision_spec.json and encoder.pt
         (all from mjwarp/export_vision.py).
UI:      http://<robot>:<http_port>/

The policy stopping (both commands below 0.1 for 1 s) means "found someone": the base halts and
the alarm is raised.

Safety, on top of the policy: starts in dry run; speeds scaled by `speed_scale`; no driving toward
a lidar return inside `safety_stop_range`; zero command on a stale scan, odometry or camera
feature, or with the head off its angle; runs end after `time_limit_s`, or when the UI stops
polling (`ui_timeout_s`).
"""

import importlib.util
import json
import math
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
import torch.nn.functional as F
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Int32, String

GRID = 24
PROMPT_COUNT = 6
PCA_DIMS = 8
PERSON_PROMPT = 2
VISION_FEATURES = GRID * (PROMPT_COUNT + PCA_DIMS + 1) + PROMPT_COUNT
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HEAD_ANGLE_DEG = 15
HEAD_TOLERANCE_DEG = 2.5
STILL_ACTION = 0.1
HOLD_STEPS = 10
ENCODE_PERIOD_S = 0.5
MIN_VISION_AGE_S = 0.3  # the youngest feature the policy ever saw in training


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class GruPolicy:
    """rsl_rl's RNNModel actor in numpy: normalizer, one GRU layer, ELU MLP."""

    def __init__(self, path: Path) -> None:
        w = dict(np.load(path))
        self._mean = w["obs_mean"]
        self._scale = 1.0 / (w["obs_std"] + 1e-2)  # rsl_rl's EmpiricalNormalization eps
        self._wi, self._wh = w["weight_ih_l0"], w["weight_hh_l0"]
        self._bi, self._bh = w["bias_ih_l0"], w["bias_hh_l0"]
        self._layers = [(w[f"w{i}"], w[f"b{i}"]) for i in range(int(w["n_layers"]))]
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros(self._wh.shape[1], dtype=np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = (obs - self._mean) * self._scale
        ir, iz, in_ = np.split(self._wi @ x + self._bi, 3)
        hr, hz, hn = np.split(self._wh @ self._h + self._bh, 3)
        r, z = _sigmoid(ir + hr), _sigmoid(iz + hz)
        self._h = (1 - z) * np.tanh(in_ + r * hn) + z * self._h
        x = self._h
        for w, b in self._layers[:-1]:
            x = w @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        w, b = self._layers[-1]
        return w @ x + b


class Encoder:
    """The traced OWL-ViT plus vision_env.FrozenEncoder.features()."""

    def __init__(self, model_dir: Path) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.jit.load(str(model_dir / "encoder.pt"), map_location=self.device).eval()
        pca = np.load(model_dir / "vision_pca.npz")
        self.pca_mean = torch.from_numpy(pca["mean"]).float().to(self.device)
        self.pca_basis = torch.from_numpy(pca["basis"]).float().to(self.device)
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        res_path = model_dir / "vision_residual.npz"
        self.residual = dict(np.load(res_path)) if res_path.exists() else None

    @staticmethod
    def _apply_residual(feats: np.ndarray, ad: dict[str, np.ndarray]) -> np.ndarray:
        aligned = feats * ad["scale"] + ad["bias"]
        z = (aligned - ad["sim_mean"]) / (ad["sim_std"] + 1e-2)
        h = z @ ad["w1"].T + ad["b1"]
        h = np.where(h > 0, h, np.expm1(np.minimum(h, 0.0)))
        score = float((h @ ad["w2"].T + ad["b2"]).squeeze())
        delta = math.tanh(score * 0.5) * float(ad["residual_gain"])
        out = aligned.copy()
        out[360] += delta
        out[361] += delta
        col_dim = PROMPT_COUNT + PCA_DIMS + 1
        for c in range(GRID):
            base = c * col_dim
            col_w = float(_sigmoid(np.array((out[base + PERSON_PROMPT] - out[360 + PERSON_PROMPT]) * 10.0 + 1.5)))
            out[base + 0] += delta * col_w
            out[base + 1] += delta * col_w
        return out.astype(np.float32)

    @torch.inference_mode()
    def __call__(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(H, W) uint8 -> the policy's features, and P(lying) per patch (GRID, GRID) for the UI."""
        x = torch.from_numpy(gray.copy()).to(self.device).float()[None, None] / 255.0
        x = F.interpolate(x.expand(-1, 3, -1, -1), size=(768, 768), mode="bicubic", antialias=True, align_corners=False)
        logits, emb = self.model(((x.clamp(0, 1) - self.mean) / self.std).half())
        L = logits.float().view(GRID, GRID, PROMPT_COUNT)
        pca = ((emb.float()[0] - self.pca_mean) @ self.pca_basis).view(GRID, GRID, PCA_DIMS)
        row = L[..., PERSON_PROMPT].argmax(dim=0)
        best = pca[row, torch.arange(GRID, device=self.device)]
        per_col = torch.cat((L.max(dim=0).values / 10.0, best, row[:, None].float() / (GRID - 1)), dim=1)
        feats = torch.cat((per_col.flatten(), L.flatten(0, 1).max(dim=0).values / 10.0)).cpu().numpy()
        if self.residual is not None:
            feats = self._apply_residual(feats, self.residual)
        return feats, torch.sigmoid(L[..., 0]).cpu().numpy()


class _UiHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: object, node: "VisionRlNode", **kwargs: object) -> None:
        self.node = node
        super().__init__(*args, **kwargs)

    def _reply(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/status":
            self._reply(json.dumps(self.node.status()).encode(), "application/json")
        elif path == "/frame.jpg":
            frame = self.node.frame_jpeg()
            if frame is None:
                self.send_error(503, "no camera frame")
                return
            self._reply(frame, "image/jpeg")
        else:
            super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        # A custom header forces a CORS preflight, so other web pages can't drive the robot.
        if self.headers.get("X-Icarus") != "1":
            self.send_error(403)
            return
        command = self.path.strip("/")
        if command not in ("start", "dry_run", "stop"):
            self.send_error(404)
            return
        self.node.command(command)
        self._reply(b"{}", "application/json")

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


class VisionRlNode(Node):
    def __init__(self) -> None:
        super().__init__("vision_rl")
        p = self.declare_parameter
        model_dir = Path(p("model_dir", str(Path.home() / "icarus_models/vision")).value)
        image_topic = p("image_topic", "/mars/main_camera/left/image_rect").value
        self._speed_scale = float(np.clip(p("speed_scale", 0.5).value, 0.0, 1.0))
        stop_range = p("safety_stop_range", 0.35).value
        self._time_limit = p("time_limit_s", 60.0).value
        self._stale_vision = p("stale_vision_s", 2.0).value
        self._ui_timeout = p("ui_timeout_s", 2.0).value
        self._alarm_enabled = p("alarm_enabled", True).value
        http_port = p("http_port", 8081).value

        share = Path(get_package_share_directory("icarus"))
        spec_ = importlib.util.spec_from_file_location("rl_nav_utils", share / "rl_nav/rl_nav_utils.py")
        self._u = importlib.util.module_from_spec(spec_)
        sys.modules["rl_nav_utils"] = self._u
        spec_.loader.exec_module(self._u)
        self._spec = self._u.NavSpec.load(share / "rl_nav/rl_nav_policy/policy_io.json")
        # Only its lidar safety check is used here.
        self._safety_range = stop_range

        self._policy = GruPolicy(model_dir / "policy.npz")
        source = model_dir / "source.txt"
        self._source = source.read_text().strip() if source.exists() else str(model_dir)
        self.get_logger().info("Loading the encoder ...")
        self._encoder = Encoder(model_dir)

        self._lock = threading.RLock()
        self._image: tuple[np.ndarray, float] | None = None
        self._scan: LaserScan | None = None
        self._scan_at = 0.0
        self._bins = np.ones(self._spec.lidar_bins, dtype=np.float32)
        self._odom_at = 0.0
        self._velocity = self._u.OdomVelocity()
        self._head: float | None = None
        self._head_at = 0.0
        self._feature: tuple[np.ndarray, float] | None = None  # features, capture time
        self._heat: np.ndarray | None = None
        self._encode_ms = 0.0
        self._ui_seen = 0.0
        self._run: str | None = None  # "driving" | "dry_run"
        self._run_started = 0.0
        self._state = "idle"
        self._message = ""
        self._history = np.zeros((self._spec.action_history, 2), dtype=np.float32)
        self._hold = 0
        self._cmd = (0.0, 0.0)
        self._holding: list[str] = []

        self._cmd_pub = self.create_publisher(Twist, "/cmd_vel_skills", 10)
        self._head_pub = self.create_publisher(Int32, "/mars/head/set_position", 10)
        self._tts_pub = self.create_publisher(String, "/brain/tts", 10)
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(String, "/mars/head/current_position", self._on_head, 10)
        self.create_timer(1.0, self._hold_head)
        self.create_timer(1.0 / self._spec.control_hz, self._tick)
        self._hold_head()

        handler = partial(_UiHandler, directory=str(share / "vision_rl_web"), node=self)
        self._http = ThreadingHTTPServer(("0.0.0.0", http_port), handler)
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        self._alive = True
        self._worker = threading.Thread(target=self._encode_loop, daemon=True)
        self._worker.start()
        self.get_logger().info(f"Vision RL ready ({self._source}); UI on http://<robot>:{http_port}/")

    # --- inputs -----------------------------------------------------------------------------

    def _on_image(self, msg: Image) -> None:
        if msg.encoding not in ("mono8", "8UC1"):
            self.get_logger().error(f"need a mono8 image, got {msg.encoding}", throttle_duration_sec=5.0)
            return
        gray = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width]
        self._image = (gray, time.monotonic())

    def _on_scan(self, msg: LaserScan) -> None:
        self._scan = msg
        self._scan_at = time.monotonic()
        self._bins = self._u.bin_scan(
            self._spec, np.asarray(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max
        )

    def _on_odom(self, msg: Odometry) -> None:
        q, pos = msg.pose.pose.orientation, msg.pose.pose.position
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._velocity.update((pos.x, pos.y, yaw), msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self._odom_at = time.monotonic()

    def _on_head(self, msg: String) -> None:
        try:
            self._head = float(json.loads(msg.data)["current_position"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return
        self._head_at = time.monotonic()

    def _hold_head(self) -> None:
        self._head_pub.publish(Int32(data=HEAD_ANGLE_DEG))

    def _encode_loop(self) -> None:
        while self._alive:
            start = time.monotonic()
            image = self._image
            if image is not None and start - image[1] < 1.0:
                feats, heat = self._encoder(image[0])
                self._feature, self._heat = (feats, image[1]), heat
                self._encode_ms = (time.monotonic() - start) * 1000.0
            time.sleep(max(0.02, ENCODE_PERIOD_S - (time.monotonic() - start)))

    # --- control ----------------------------------------------------------------------------

    def command(self, name: str) -> None:
        """Called from the HTTP thread."""
        with self._lock:
            if name == "stop":
                self._finish("stopped", "Stopped from the UI")
                return
            self._finish("idle", "")
            self._policy.reset()
            self._history[:] = 0.0
            self._hold = 0
            self._ui_seen = self._run_started = time.monotonic()
            self._run = "driving" if name == "start" else "dry_run"
            self._state, self._message = self._run, ""
            self.get_logger().info(f"Run started: {self._run}")

    def _finish(self, state: str, message: str) -> None:
        with self._lock:
            if self._run == "driving":
                self._cmd_pub.publish(Twist())  # then silence: the mux hands the base back
            if self._run is not None:
                self.get_logger().info(message or state)
            self._run, self._cmd = None, (0.0, 0.0)
            self._state, self._message = state, message

    def _problems(self, now: float) -> list[str]:
        problems = []
        if now - self._scan_at > 0.6:
            problems.append("lidar stale")
        if now - self._odom_at > 0.3:
            problems.append("odometry stale")
        if self._feature is None or now - self._feature[1] > self._stale_vision:
            problems.append("camera features stale")
        if self._head is None or now - self._head_at > 2.0 or abs(self._head - HEAD_ANGLE_DEG) > HEAD_TOLERANCE_DEG:
            problems.append(f"head not at {HEAD_ANGLE_DEG} deg")
        return problems

    def _blocked(self, linear: float) -> bool:
        if linear == 0.0:
            return False
        centers = self._spec.bin_centers()
        ahead = np.abs(centers) <= math.radians(60) if linear > 0 else np.abs(centers) >= math.radians(120)
        return bool((self._bins[ahead] * self._spec.lidar_max_range < self._safety_range).any())

    def _tick(self) -> None:
        with self._lock:
            if self._run is None:
                return
            now = time.monotonic()
            if now - self._run_started > self._time_limit:
                self._finish("timeout", f"No stop within {self._time_limit:.0f} s")
                return
            if now - self._ui_seen > self._ui_timeout:
                self._finish("stopped", "Lost contact with the UI")
                return
            self._holding = self._problems(now)
            if self._holding:
                self._hold = 0
                self._send(0.0, 0.0)
                return
            features, captured = self._feature
            age = min(1.0, max(MIN_VISION_AGE_S, now - captured))
            # Frames from before this run started are not part of its memory.
            if captured < self._run_started:
                features, age = np.zeros(VISION_FEATURES, dtype=np.float32), 1.0
            velocity = np.array(self._velocity.value) / (self._spec.max_forward_speed, self._spec.max_turn_rate)
            obs = np.concatenate((self._bins, features, [age], velocity, self._history.ravel())).astype(np.float32)
            action = np.clip(self._policy(obs), -1.0, 1.0)
            self._history = np.roll(self._history, 1, axis=0)
            self._history[0] = action
            self._hold = self._hold + 1 if np.all(np.abs(action) < STILL_ACTION) else 0
            if self._hold >= HOLD_STEPS:
                self._found()
                return
            linear = float(action[0]) * self._spec.max_forward_speed * self._speed_scale
            angular = float(action[1]) * self._spec.max_turn_rate * self._speed_scale
            if self._blocked(linear):
                linear = 0.0
                self._holding = ["obstacle: forward motion blocked"]
            self._send(linear, angular)

    def _send(self, linear: float, angular: float) -> None:
        self._cmd = (linear, angular)
        if self._run != "driving":
            return
        twist = Twist()
        twist.linear.x, twist.angular.z = linear, angular
        self._cmd_pub.publish(twist)

    def _found(self) -> None:
        dry = self._run == "dry_run"
        self._finish("found", "Policy stopped: person found" + (" (dry run)" if dry else ""))
        if self._alarm_enabled and not dry:
            self._tts_pub.publish(String(data="Person down! Person down! I need help here!"))

    # --- UI ---------------------------------------------------------------------------------

    def status(self) -> dict:
        now = time.monotonic()
        self._ui_seen = now
        heat = self._heat
        return {
            "state": self._state,
            "message": self._message,
            "problems": self._problems(now),
            "holding": self._holding if self._run else [],
            "cmd": [round(v, 3) for v in self._cmd],
            "hold": self._hold,
            "elapsed": round(now - self._run_started, 1) if self._run else None,
            "head": None if self._head is None else round(self._head, 1),
            "encode_ms": round(self._encode_ms),
            "speed_scale": self._speed_scale,
            "safety_stop_range": self._safety_range,
            "policy": self._source,
            "bins_m": [round(float(b) * self._spec.lidar_max_range, 2) for b in self._bins],
            "max_lying": None if heat is None else round(float(heat.max()), 3),
        }

    def frame_jpeg(self) -> bytes | None:
        image, heat = self._image, self._heat
        if image is None:
            return None
        view = cv2.cvtColor(image[0].copy(), cv2.COLOR_GRAY2BGR)
        if heat is not None:
            big = cv2.resize(heat, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
            alpha = np.clip(big * 2.5, 0.0, 0.7)[..., None]
            view = (view * (1 - alpha) + np.array([0, 80, 255]) * alpha).astype(np.uint8)
        ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return jpeg.tobytes() if ok else None

    def stop(self) -> None:
        self._alive = False
        self._finish("stopped", "Node shutting down")
        self._http.shutdown()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VisionRlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
