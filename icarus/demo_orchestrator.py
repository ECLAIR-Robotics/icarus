"""Unified Icarus Demo Hub Server & Mission Orchestrator.

Serves the multi-demo browser UI (`web/index.html`) and coordinates all 5 integrated modules:
  1. SLAM Mapping & Navigation (`sri/slam-navigation`)
  2. VLM High-Level Room Planner (`nidhi-vlm` + Claude Vision API via `vlm_slam_planner.py`)
  3. Vision Distress RL Policy (`vision-rl-distress` — OWL-ViT + GRU `policy.onnx`)
  4. MVP Person Approach (`mvp` — YOLO26s-Pose + Nav2)
  5. Cart-Pole Balancer (`Lalith-MjWarp-Test` — `mjwarp/Checkpoint_Saves/cartpole_ppo.pt`)

Works in BOTH live ROS 2 mode (on MARS Jetson or with rosbridge/sim) and standalone
interactive browser demo mode (zero ROS 2 / GPU required).

Run standalone:
    python3 icarus/demo_orchestrator.py --port 8090

Run as a ROS 2 node:
    ros2 run icarus demo_orchestrator
    ros2 launch icarus demo.launch.py
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from icarus.vlm_slam_planner import (  # noqa: E402
    DEFAULT_PROMPT,
    PRIORITY_MODES,
    MapGrid,
    VlmSlamPlannerEngine,
)

def _resolve_web_root() -> Path:
    if (REPO_ROOT / "web" / "index.html").exists():
        return REPO_ROOT / "web"
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("icarus")) / "web"
    except Exception:
        return REPO_ROOT / "web"


WEB_ROOT = _resolve_web_root()
CARTPOLE_CKPT = REPO_ROOT / "mjwarp" / "Checkpoint_Saves" / "cartpole_ppo.pt"


def _resolve_cartpole_npz() -> Path | None:
    cand = REPO_ROOT / "mjwarp" / "Checkpoint_Saves" / "cartpole_ppo.npz"
    if cand.exists():
        return cand
    try:
        from ament_index_python.packages import get_package_share_directory

        installed = Path(get_package_share_directory("icarus")) / "cartpole" / "cartpole_ppo.npz"
        if installed.exists():
            return installed
    except Exception:
        pass
    return None

# Exact reward / cost function specification from mjwarp/nav_env.py and mjwarp/vision_env.py
RL_COST_FUNCTION_SPEC = {
    "policy_name": "VisionDistressEnv (GRU Actor-Critic, rsl_rl PPO)",
    "control_hz": 10.0,
    "obs_dim": 415,
    "obs_breakdown": "40 lidar bins + 2 odom vel + 6 action history + 367 OWL-ViT column features",
    "action_dim": 2,
    "action_bounds": "forward ∈ [-0.4, +0.4] m/s, turn ∈ [-1.0, +1.0] rad/s",
    "architecture": "ObsNorm(415) → GRU(256, 1-layer) → MLP(256→128→2, ELU)",
    "checkpoint_summary": "Best: model_4050.pt (55.1% overall / ~69% person-episode success, 24.0% collision)",
    "base_terms": [
        {
            "key": "progress",
            "name": "Goal Progress",
            "constant": "REWARD_PROGRESS",
            "weight": "+10.0",
            "sign": "reward",
            "formula": "+10.0 · (d_{t-1} − d_t)",
            "description": "Gated on target seen & present; measures target footprint clearance reduction (m).",
        },
        {
            "key": "goal",
            "name": "Arrival Success (Terminal)",
            "constant": "REWARD_GOAL",
            "weight": "+10.0",
            "sign": "reward",
            "formula": "+10.0 if hold_steps ≥ 10",
            "description": "Awarded after holding still (|a| < 0.1) for 1.0 s within 0.5 m & ±0.7 rad of lying person.",
        },
        {
            "key": "collision",
            "name": "Collision Penalty (Terminal)",
            "constant": "REWARD_COLLISION",
            "weight": "−10.0",
            "sign": "cost",
            "formula": "−10.0 if clearance < 0",
            "description": "Ends episode on contact with any wall, obstacle, decoy, or target person.",
        },
        {
            "key": "proximity",
            "name": "Obstacle Proximity Cost",
            "constant": "REWARD_PROXIMITY",
            "weight": "−0.10",
            "sign": "cost",
            "formula": "−0.1 · max(0, 0.2 − c) / 0.2",
            "description": "Linear repulsion cost inside 0.20 m clearance margin around walls & obstacles.",
        },
        {
            "key": "action_rate",
            "name": "Action Smoothness Cost",
            "constant": "REWARD_ACTION_RATE",
            "weight": "−0.01",
            "sign": "cost",
            "formula": "−0.01 · ‖a_t − a_{t-1}‖²",
            "description": "Penalizes abrupt forward/turn velocity commands between 10 Hz control steps.",
        },
        {
            "key": "time",
            "name": "Step Time Cost",
            "constant": "REWARD_TIME",
            "weight": "−0.01",
            "sign": "cost",
            "formula": "−0.01 / step",
            "description": "Small per-step living cost encouraging faster room search and approach.",
        },
    ],
    "vision_terms": [
        {
            "key": "explore",
            "name": "Floor Coverage Exploration",
            "constant": "REWARD_EXPLORE_TOTAL",
            "weight": "+5.0",
            "sign": "reward",
            "formula": "+5.0 · (Δcells / N_room)",
            "description": "Rewards sweeping unvisited 0.25 m floor cells inside camera FOV (0.55–3.5 m) until target is seen.",
        },
        {
            "key": "first_seen",
            "name": "First Sighting Bonus",
            "constant": "REWARD_FIRST_SEEN",
            "weight": "+1.0",
            "sign": "reward",
            "formula": "+1.0 (one-time)",
            "description": "Triggered once when ≥ 400 pixels of the lying person enter view within 4.5 m.",
        },
        {
            "key": "hold",
            "name": "Arrival Zone Hold",
            "constant": "REWARD_HOLD",
            "weight": "+0.30 / step",
            "sign": "reward",
            "formula": "+0.3 · 𝟙(in_zone ∧ still)",
            "description": "Dense shaping reward for stopping in front of the lying person (10 steps = 1.0 s → Goal).",
        },
        {
            "key": "false_stop",
            "name": "False Stop Penalty",
            "constant": "REWARD_FALSE_STOP",
            "weight": "−0.03 / step",
            "sign": "cost",
            "formula": "−0.03 · 𝟙(still ∧ ¬in_zone)",
            "description": "Penalizes stopping prematurely in empty rooms or in front of upright distractors.",
        },
    ],
}


class CartPoleSim:
    """Interactive 2D-tilt (pitch/roll) inverted pendulum on a mobile base.

    Matches Lalith-MjWarp-Test's `web_ui.py` telemetry schema so the UI works identically
    whether connected to a live MuJoCo Warp `web_ui.py` server or this built-in sim.
    """

    POLE_LEN = 0.70
    GRAVITY = 9.81
    FALL_RAD = math.radians(55.0)

    def __init__(self, proxy_url: str | None = None) -> None:
        self.proxy_url = proxy_url.rstrip("/") if proxy_url else None
        self.lock = threading.Lock()
        self.controller_enabled = True
        self.drive_robot = False       # explicit safety arm switch for physical MARS base
        self.speed_scale = 0.85        # fraction of (0.8 m/s, 1.8 rad/s) for slippery floors
        self.last_cmd_vel = [0.0, 0.0] # [linear_x m/s, angular_z rad/s] sent to /cmd_vel_skills
        npz_path = _resolve_cartpole_npz()
        self._ppo_weights: dict[str, np.ndarray] | None = None
        if npz_path is not None:
            try:
                self._ppo_weights = dict(np.load(npz_path))
            except Exception:
                self._ppo_weights = None
        self.has_checkpoint = self._ppo_weights is not None or CARTPOLE_CKPT.exists()
        self.policy_label = (
            "Lalith cartpole_ppo.pt (PPO live)"
            if self._ppo_weights is not None
            else "LQR/PD Stabilizer (fallback)"
        )
        self._obs_hist = np.zeros((4, 7), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.theta_x = 0.03   # forward tilt rad
            self.theta_y = -0.02  # left tilt rad
            self.omega_x = 0.0    # forward tilt rate (pole.py +y angular vel)
            self.omega_y = 0.0    # left tilt rate (pole.py -x angular vel)
            self.base_x = 0.0
            self.base_y = 0.0
            self.base_vx = 0.0
            self.base_vy = 0.0
            self.base_yaw = 0.0
            self.yaw_rate = 0.0
            self.action = [0.0, 0.0]
            self.push_f = 0.0
            self.push_l = 0.0
            self.push_until = 0.0
            self.falls = 0
            self._obs_hist[:] = 0.0
            self.last_t = time.monotonic()

    def command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if self.proxy_url:
            try:
                req = urllib.request.Request(
                    f"{self.proxy_url}/api/command",
                    data=json.dumps(cmd).encode("utf-8"),
                    headers={"content-type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    return {"ok": True, "proxied": True, "status": resp.status}
            except Exception as exc:
                return {"ok": False, "proxied": True, "error": str(exc)}

        ctype = cmd.get("type")
        with self.lock:
            if ctype == "reset":
                self.theta_x, self.theta_y = 0.02, -0.01
                self.omega_x, self.omega_y = 0.0, 0.0
                self.base_x, self.base_y = 0.0, 0.0
                self.base_vx, self.base_vy = 0.0, 0.0
                self.push_f, self.push_l = 0.0, 0.0
            elif ctype == "kick":
                deg = max(2.0, min(45.0, float(cmd.get("deg", 15.0))))
                fwd = float(cmd.get("forward", 1.0))
                left = float(cmd.get("left", 0.0))
                norm = math.hypot(fwd, left) or 1.0
                rad = math.radians(deg)
                self.theta_x = max(-0.9, min(0.9, self.theta_x + rad * (fwd / norm)))
                self.theta_y = max(-0.9, min(0.9, self.theta_y + rad * (left / norm)))
                self.omega_x += 0.35 * rad * (fwd / norm)
                self.omega_y += 0.35 * rad * (left / norm)
            elif ctype == "push":
                self.push_f = max(-3.0, min(3.0, float(cmd.get("forward", 0.0))))
                self.push_l = max(-3.0, min(3.0, float(cmd.get("left", 0.0))))
                self.push_until = time.monotonic() + 0.30
            elif ctype == "toggle_controller":
                self.controller_enabled = bool(cmd.get("enabled", not self.controller_enabled))
            elif ctype == "set_drive_robot":
                self.drive_robot = bool(cmd.get("enabled", False))
                if not self.drive_robot:
                    self.last_cmd_vel = [0.0, 0.0]
            elif ctype == "set_speed_scale":
                self.speed_scale = max(0.2, min(1.5, float(cmd.get("scale", 0.85))))
        return {"ok": True, "proxied": False, "drive_robot": self.drive_robot, "speed_scale": self.speed_scale}

    def _ppo_infer(self) -> tuple[float, float]:
        """Run Lalith's trained 28->64->64->2 Tanh PPO actor (mjwarp/policy.py)."""
        assert self._ppo_weights is not None
        obs7 = np.array([
            math.sin(self.theta_x),
            math.sin(self.theta_y),
            -self.omega_y,          # pole.py omega_x: rotation about +x tilts toward -y
            self.omega_x,           # pole.py omega_y: rotation about +y tilts toward +x
            0.0,
            self.base_vx / 2.0,
            self.yaw_rate / 6.0,
        ], dtype=np.float32)
        self._obs_hist[:-1] = self._obs_hist[1:]
        self._obs_hist[-1] = obs7
        x = self._obs_hist.reshape(-1)
        w = self._ppo_weights
        h = np.tanh(w["w0"] @ x + w["b0"])
        h = np.tanh(w["w1"] @ h + w["b1"])
        act = np.tanh(w["w2"] @ h + w["b2"])
        return float(act[0]), float(act[1])

    def step(self, dt: float) -> None:
        if self.proxy_url:
            return
        with self.lock:
            now = time.monotonic()
            pf = self.push_f if now < self.push_until else 0.0
            pl = self.push_l if now < self.push_until else 0.0

            if self.controller_enabled:
                if self._ppo_weights is not None:
                    fwd_act, turn_act = self._ppo_infer()
                    self.action = [round(fwd_act, 3), round(turn_act, 3)]
                    self.yaw_rate = turn_act * 1.0
                else:
                    fwd_act = max(-1.0, min(1.0, (18.0 * self.theta_x + 4.8 * self.omega_x) / 6.0))
                    turn_act = max(-1.0, min(1.0, (-18.0 * self.theta_y - 4.8 * self.omega_y) / 6.0))
                    self.action = [round(fwd_act, 3), round(turn_act, 3)]
                    self.yaw_rate = turn_act * 1.0
                # Virtual cart acceleration responds to the policy action so the rod stabilizes visually
                ax_cmd = max(-7.5, min(7.5, 6.5 * fwd_act + 10.0 * self.theta_x + 3.0 * self.omega_x))
                ay_cmd = max(-7.5, min(7.5, -6.5 * turn_act + 10.0 * self.theta_y + 3.0 * self.omega_y))
            else:
                ax_cmd, ay_cmd = 0.0, 0.0
                self.yaw_rate = 0.0
                self.action = [0.0, 0.0]

            # Sub-step inverted pendulum ODE
            n_sub = 4
            h = dt / n_sub
            g_over_l = self.GRAVITY / self.POLE_LEN
            for _ in range(n_sub):
                # Tip push force adds angular acceleration ~ F / (m * L)
                alpha_x = g_over_l * math.sin(self.theta_x) - (ax_cmd / self.POLE_LEN) * math.cos(self.theta_x) + 3.2 * pf - 0.12 * self.omega_x
                alpha_y = g_over_l * math.sin(self.theta_y) - (ay_cmd / self.POLE_LEN) * math.cos(self.theta_y) + 3.2 * pl - 0.12 * self.omega_y
                self.omega_x += alpha_x * h
                self.omega_y += alpha_y * h
                self.theta_x += self.omega_x * h
                self.theta_y += self.omega_y * h
                self.base_vx = (self.base_vx + ax_cmd * h) * 0.992
                self.base_vy = (self.base_vy + ay_cmd * h) * 0.992
                self.base_x += self.base_vx * h
                self.base_y += self.base_vy * h

            tilt = math.hypot(self.theta_x, self.theta_y)
            if tilt > self.FALL_RAD:
                self.falls += 1
                self.theta_x, self.theta_y = 0.04, -0.02
                self.omega_x, self.omega_y = 0.0, 0.0
                self.base_vx, self.base_vy = 0.0, 0.0

    def desired_cmd_vel(self) -> tuple[float, float] | None:
        """Return (linear_x m/s, angular_z rad/s) for the physical robot when drive_robot is armed."""
        with self.lock:
            if not self.drive_robot:
                return None
            if not self.controller_enabled:
                self.last_cmd_vel = [0.0, 0.0]
                return (0.0, 0.0)
            tilt_deg = math.degrees(min(math.pi / 2, math.hypot(self.theta_x, self.theta_y)))
            if tilt_deg < 1.0 and abs(self.base_vx) < 0.03 and abs(self.base_vy) < 0.03 and abs(self.action[0]) < 0.04:
                self.last_cmd_vel = [0.0, 0.0]
                return (0.0, 0.0)
            # Drive MARS directly from the PPO policy's (forward, turn) output scaled by speed_scale
            lin = max(-1.0, min(1.0, float(self.action[0]))) * 0.8 * self.speed_scale
            ang = max(-1.0, min(1.0, float(self.action[1]))) * 1.8 * self.speed_scale
            self.last_cmd_vel = [round(lin, 3), round(ang, 3)]
            return (lin, ang)

    def state_dict(self) -> dict[str, Any]:
        with self.lock:
            ax = math.sin(self.theta_x)
            ay = math.sin(self.theta_y)
            tilt_deg = math.degrees(min(math.pi / 2, math.hypot(self.theta_x, self.theta_y)))
            return {
                "mode": "mjwarp_proxy" if self.proxy_url else "interactive_sim",
                "proxy_url": self.proxy_url,
                "has_checkpoint": self.has_checkpoint,
                "policy_label": self.policy_label,
                "controller_enabled": self.controller_enabled,
                "drive_robot": self.drive_robot,
                "speed_scale": round(self.speed_scale, 2),
                "cmd_vel": list(self.last_cmd_vel),
                "tilt_deg": round(tilt_deg, 2),
                "axis": [round(ax, 4), round(ay, 4)],
                "omega": [round(self.omega_x, 3), round(self.omega_y, 3)],
                "forward_mps": round(self.base_vx, 3),
                "lateral_mps": round(self.base_vy, 3),
                "base": [round(self.base_x, 3), round(self.base_y, 3), 0.0],
                "action": list(self.action),
                "falls": self.falls,
                "sim_hz": 100.0,
            }


class DemoOrchestrator:
    """Central state machine coordinating SLAM, VLM Planner, Distress RL, MVP, and Cart-Pole."""

    def __init__(
        self,
        enable_ros: bool = False,
        cartpole_url: str | None = None,
        vision_rl_url: str | None = None,
        mvp_url: str | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.vlm = VlmSlamPlannerEngine()
        self.cartpole = CartPoleSim(proxy_url=cartpole_url)
        self.vision_rl_url = (vision_rl_url or "http://127.0.0.1:8081").rstrip("/")
        self.mvp_url = (mvp_url or "http://127.0.0.1:8766").rstrip("/")
        self._no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._procs: dict[str, subprocess.Popen] = {}
        self._vision_rl_online = False
        self._mvp_online = False
        self._last_health_check = 0.0
        self.ros_connected = False
        self._ros_node = None
        self._cam_lock = threading.Lock()
        self._cam_frames: dict[str, tuple[bytes, float]] = {}  # source -> (jpeg_bytes, timestamp)

        # SLAM / Nav state
        self.slam_status = "active (sim)"
        self.nav_mode = "mapping"
        self.goal_m: tuple[float, float] | None = None
        self.nav_state = "idle"  # idle | navigating | reached
        self.trail_m: list[list[float]] = []

        # Distress RL & MVP state
        self.finder_mode = "vision_rl"  # vision_rl | mvp | both
        self.finder_active = False
        self.head_angle_deg = 15
        self.prior_bins = [0.0] * 16
        self.detections: list[dict[str, Any]] = []
        self.person_found = False
        self.hold_progress = 0.0  # 0..1 (10 steps at 10Hz)
        self.live_reward_terms = {
            "progress": 0.0,
            "explore": 0.0,
            "first_seen": 0.0,
            "hold": 0.0,
            "proximity": 0.0,
            "action_rate": 0.0,
            "time": -0.01,
            "false_stop": 0.0,
            "total": -0.01,
        }
        self.mvp_state = "Idle"  # Idle | Detection | Approach | Arrived

        # Full Tandem Mission state machine
        # IDLE -> VLM_PLANNING -> NAVIGATING_TO_ROOM -> LOCAL_SEARCH -> PERSON_FOUND -> COMPLETE
        self.mission_state = "IDLE"
        self.mission_active = False
        self.mission_target_region: str | None = None
        self.mission_search_ticks = 0
        self.event_log: list[dict[str, Any]] = []
        self._log("system", "Demo Orchestrator initialized (all 5 modules ready).")

        if enable_ros:
            self._try_start_ros()

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _log(self, source: str, message: str) -> None:
        self.event_log.append({
            "t": time.strftime("%H:%M:%S"),
            "source": source,
            "message": message,
        })
        if len(self.event_log) > 80:
            self.event_log = self.event_log[-80:]

    def _try_start_ros(self) -> None:
        try:
            import rclpy
            from geometry_msgs.msg import PoseStamped, Twist
            from nav_msgs.msg import OccupancyGrid
            from rclpy.node import Node
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
            from sensor_msgs.msg import CompressedImage, Image as RosImage
            from std_msgs.msg import Float32MultiArray, Int32, String
        except ImportError:
            self._log("ros", "rclpy not available — running in interactive browser simulation mode.")
            return

        orch = self

        class BridgeNode(Node):
            def __init__(self) -> None:
                super().__init__("icarus_demo_orchestrator")
                qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
                self.create_subscription(OccupancyGrid, "/map", self._on_map, qos)
                self.create_subscription(String, "/icarus/slam_navigation/status", self._on_slam_status, qos)
                self.create_subscription(String, "/nav/current_mode", self._on_nav_mode, 10)
                self.create_subscription(String, "/icarus/distress/detections", self._on_distress, 10)
                self.create_subscription(Float32MultiArray, "/icarus/distress/prior", self._on_prior, 10)
                self.create_subscription(
                    CompressedImage,
                    "/mars/main_camera/left/image_rect_color/compressed",
                    self._on_cam_compressed,
                    qos_profile_sensor_data,
                )
                self.create_subscription(
                    RosImage,
                    "/icarus/distress/debug_image",
                    self._on_distress_img,
                    qos_profile_sensor_data,
                )
                self.create_subscription(
                    RosImage,
                    "/mars/main_camera/left/image_rect",
                    self._on_cam_raw,
                    qos_profile_sensor_data,
                )

                self.goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)
                self.teleop_pub = self.create_publisher(Twist, "/cmd_vel_teleop", 10)
                self.skills_vel_pub = self.create_publisher(Twist, "/cmd_vel_skills", 10)
                self.head_pub = self.create_publisher(Int32, "/mars/head/set_position", 10)
                self.vlm_cmd_pub = self.create_publisher(String, "/icarus/vlm_planner/command", 10)

            def _on_map(self, msg: OccupancyGrid) -> None:
                grid = MapGrid.from_occupancy_grid(
                    msg.info.width, msg.info.height, msg.info.resolution,
                    msg.info.origin.position.x, msg.info.origin.position.y, msg.data,
                )
                with orch.lock:
                    orch.vlm.load_map_grid(grid)

            def _on_slam_status(self, msg: String) -> None:
                with orch.lock:
                    orch.slam_status = msg.data

            def _on_nav_mode(self, msg: String) -> None:
                with orch.lock:
                    orch.nav_mode = msg.data

            def _on_distress(self, msg: String) -> None:
                try:
                    data = json.loads(msg.data)
                except Exception:
                    return
                with orch.lock:
                    orch.detections = data.get("detections", [])
                    orch.person_found = bool(data.get("target"))

            def _on_prior(self, msg: Float32MultiArray) -> None:
                with orch.lock:
                    vals = list(msg.data)[:16]
                    orch.prior_bins = [round(float(v), 3) for v in vals] + [0.0] * max(0, 16 - len(vals))

            def _on_cam_compressed(self, msg: CompressedImage) -> None:
                if msg.data:
                    orch._store_camera_frame("rgb", bytes(msg.data))

            def _encode_ros_image(self, msg: RosImage) -> bytes | None:
                try:
                    h, w = int(msg.height), int(msg.width)
                    enc = msg.encoding.lower()
                    raw = np.frombuffer(msg.data, dtype=np.uint8)
                    if enc in ("mono8", "8uc1"):
                        img = Image.fromarray(raw.reshape(h, w), mode="L").convert("RGB")
                    elif enc in ("rgb8",):
                        img = Image.fromarray(raw.reshape(h, w, 3), mode="RGB")
                    elif enc in ("bgr8",):
                        img = Image.fromarray(raw.reshape(h, w, 3)[:, :, ::-1], mode="RGB")
                    else:
                        return None
                    if w > 640:
                        img = img.resize((640, int(h * 640 / w)), Image.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=75)
                    return buf.getvalue()
                except Exception:
                    return None

            def _on_distress_img(self, msg: RosImage) -> None:
                jpg = self._encode_ros_image(msg)
                if jpg:
                    orch._store_camera_frame("distress", jpg)

            def _on_cam_raw(self, msg: RosImage) -> None:
                # Only encode mono8 raw fallback if compressed color hasn't arrived recently
                with orch._cam_lock:
                    rgb = orch._cam_frames.get("rgb")
                    if rgb and (time.monotonic() - rgb[1]) < 2.0:
                        return
                jpg = self._encode_ros_image(msg)
                if jpg:
                    orch._store_camera_frame("mono", jpg)

            def send_goal(self, x: float, y: float, yaw: float = 0.0) -> None:
                p = PoseStamped()
                p.header.frame_id = "map"
                p.pose.position.x = float(x)
                p.pose.position.y = float(y)
                p.pose.orientation.z = math.sin(yaw * 0.5)
                p.pose.orientation.w = math.cos(yaw * 0.5)
                self.goal_pub.publish(p)

            def send_teleop(self, lin: float, ang: float) -> None:
                t = Twist()
                t.linear.x = float(lin)
                t.angular.z = float(ang)
                self.teleop_pub.publish(t)

            def send_skills_vel(self, lin: float, ang: float) -> None:
                t = Twist()
                t.linear.x = float(lin)
                t.angular.z = float(ang)
                self.skills_vel_pub.publish(t)

            def send_head(self, deg: int) -> None:
                m = Int32()
                m.data = int(deg)
                self.head_pub.publish(m)

        def spin_ros() -> None:
            try:
                rclpy.init()
                node = BridgeNode()
                self._ros_node = node
                self.ros_connected = True
                self.slam_status = "connected (ROS 2)"
                self._log("ros", "Connected to ROS 2 graph (/map, /goal_pose, /icarus/distress/*).")
                rclpy.spin(node)
            except Exception as exc:
                self._log("ros", f"ROS 2 bridge unavailable ({exc}); staying in sim mode.")

        threading.Thread(target=spin_ros, daemon=True).start()

    # ---- Commands from Browser UI ----

    def _store_camera_frame(self, source: str, jpeg_bytes: bytes) -> None:
        with self._cam_lock:
            self._cam_frames[source] = (jpeg_bytes, time.monotonic())

    def get_camera_jpeg(self, source: str = "auto") -> bytes:
        """Return latest camera JPEG (from ROS 2 camera, distress overlay, vision_rl :8081, or sim placeholder)."""
        now = time.monotonic()
        if source == "vision_rl" and self.vision_rl_url:
            try:
                with urllib.request.urlopen(f"{self.vision_rl_url}/frame.jpg", timeout=0.6) as resp:
                    return resp.read()
            except Exception:
                pass

        with self._cam_lock:
            order = (
                ["distress", "rgb", "mono"]
                if source == "auto"
                else ([source, "rgb", "mono"] if source != "rgb" else ["rgb", "mono"])
            )
            for key in order:
                item = self._cam_frames.get(key)
                if item and (now - item[1]) < 5.0:
                    return item[0]

        if source == "auto" and self.vision_rl_url:
            try:
                with urllib.request.urlopen(f"{self.vision_rl_url}/frame.jpg", timeout=0.4) as resp:
                    return resp.read()
            except Exception:
                pass

        return self._render_placeholder_camera_jpeg()

    def _render_placeholder_camera_jpeg(self) -> bytes:
        img = Image.new("RGB", (640, 360), (15, 23, 42))
        draw = ImageDraw.Draw(img)
        draw.rectangle((16, 16, 624, 344), outline=(51, 65, 85), width=2)
        status = "ROS 2 CONNECTED — WAITING FOR /mars/main_camera/left" if self.ros_connected else "SIM MODE — LIVE CAMERA AVAILABLE ON MARS ROBOT"
        draw.text((34, 34), "ICARUS HEAD CAMERA STREAM", fill=(56, 189, 248))
        draw.text((34, 62), status, fill=(148, 163, 184))
        with self.lock:
            draw.text((34, 96), f"Finder: {self.finder_mode} | Head: {self.head_angle_deg} deg | Mission: {self.mission_state}", fill=(226, 232, 240))
            if self.detections:
                d = self.detections[0]
                draw.rectangle((210, 150, 430, 290), outline=(239, 68, 68), width=3)
                draw.text((220, 158), f"{d['label']} ({d['score']}, {d['distance_m']}m)", fill=(248, 113, 113))
        draw.text((34, 316), time.strftime("%Y-%m-%d %H:%M:%S"), fill=(100, 116, 139))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return buf.getvalue()

    def handle_slam_goal(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if "px" in payload and "py" in payload and self.vlm.grid is not None:
                wx, wy = self.vlm.grid.px_to_world(float(payload["px"]), float(payload["py"]))
            else:
                wx, wy = float(payload["x"]), float(payload["y"])
            self.goal_m = (wx, wy)
            self.nav_state = "navigating"
            self._log("slam", f"Goal sent to /goal_pose: ({wx:.2f}, {wy:.2f}) m")
            if self._ros_node is not None:
                self._ros_node.send_goal(wx, wy)
        return {"ok": True, "goal_m": [round(wx, 3), round(wy, 3)]}

    def handle_slam_teleop(self, payload: dict[str, Any]) -> dict[str, Any]:
        lin = max(-0.4, min(0.4, float(payload.get("linear", 0.0))))
        ang = max(-1.0, min(1.0, float(payload.get("angular", 0.0))))
        with self.lock:
            if self._ros_node is not None:
                self._ros_node.send_teleop(lin, ang)
            else:
                rx, ry, yaw = self.vlm.robot_m
                yaw += ang * 0.25
                rx += lin * 0.25 * math.cos(yaw)
                ry += lin * 0.25 * math.sin(yaw)
                self.vlm.set_robot_pose(rx, ry, yaw)
        return {"ok": True}

    def handle_slam_reset(self) -> dict[str, Any]:
        """Reset SLAM Toolbox's live map to start mapping from scratch, and clear VLM room memory."""
        with self.lock:
            self.trail_m.clear()
            self.goal_m = None
            self.nav_state = "idle"
            self.vlm.reset_visits()
            self._log("slam", "Requested SLAM map reset (starting fresh map).")

        if self.ros_connected:
            def _do_reset() -> None:
                # Try slam_toolbox's /slam_toolbox/reset service; fall back to cycling mapping mode
                r = subprocess.run(
                    ["ros2", "service", "call", "/slam_toolbox/reset", "slam_toolbox/srv/Reset", "{}"],
                    capture_output=True, text=True, timeout=10, check=False,
                )
                if r.returncode == 0:
                    with self.lock:
                        self._log("slam", "SLAM Toolbox map reset via /slam_toolbox/reset.")
                else:
                    subprocess.run(
                        ["ros2", "service", "call", "/nav/change_mode", "brain_messages/srv/ChangeNavigationMode", "{mode: 'idle'}"],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                    time.sleep(1.5)
                    subprocess.run(
                        ["ros2", "service", "call", "/nav/change_mode", "brain_messages/srv/ChangeNavigationMode", "{mode: 'mapping'}"],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                    with self.lock:
                        self._log("slam", "Cycled Innate nav mode idle -> mapping to start fresh SLAM map.")

            threading.Thread(target=_do_reset, daemon=True).start()
        return {"ok": True}

    def handle_vlm_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = payload.get("prompt")
        priority_mode = payload.get("priority_mode")
        custom_order = payload.get("custom_priority_order")
        use_vlm = bool(payload.get("use_vlm", True))
        api_key = payload.get("api_key") or None
        model = payload.get("model") or None
        send_goal = bool(payload.get("send_goal", False))

        # Run VLM call outside the short state lock so SSE/polling doesn't block during API latency
        decision = self.vlm.plan_next(
            prompt=prompt,
            priority_mode=priority_mode,
            custom_priority_order=custom_order,
            use_vlm=use_vlm,
            api_key=api_key,
            model=model,
        )
        with self.lock:
            self._log(
                "vlm",
                f"[{decision.planner_source}] → {decision.target_region or 'DONE'}: {decision.reasoning}",
            )
            if send_goal and decision.target_m is not None:
                self.goal_m = decision.target_m
                self.nav_state = "navigating"
                self.mission_target_region = decision.target_region
                if self._ros_node is not None:
                    self._ros_node.send_goal(decision.target_m[0], decision.target_m[1])
                self._log("slam", f"Dispatched VLM waypoint {decision.target_region} ({decision.target_m[0]:.2f}, {decision.target_m[1]:.2f}) m")
        return {"ok": True, "decision": decision.to_dict()}

    def handle_vlm_region(self, payload: dict[str, Any]) -> dict[str, Any]:
        rid = str(payload.get("region_id", ""))
        with self.lock:
            if payload.get("action") == "reset":
                self.vlm.reset_visits()
                self._log("vlm", "Reset visited status on all rooms.")
            else:
                count = payload.get("people")
                visited = payload.get("visited")
                self.vlm.set_region_people(rid, count, visited)
                self._log("vlm", f"Updated {rid}: people={count}, visited={visited}")
        return {"ok": True}

    def _proxy_vision_rl(self, cmd: str) -> bool:
        if not self.vision_rl_url:
            return False
        try:
            req = urllib.request.Request(
                f"{self.vision_rl_url}/{cmd}",
                data=b"",
                headers={"X-Icarus": "1"},
                method="POST",
            )
            with self._no_proxy.open(req, timeout=1.5):
                pass
            self._log("finder", f"Forwarded '{cmd}' to vision_rl_node ({self.vision_rl_url}).")
            return True
        except Exception as exc:
            self._log("finder", f"vision_rl_node unreachable on {self.vision_rl_url} ({exc}). Click 'Launch Vision RL' or run icarus-demo-rl.")
            return False

    def _service_alive(self, url: str) -> bool:
        try:
            with self._no_proxy.open(f"{url}/status", timeout=0.4) as resp:
                return resp.status == 200
        except Exception:
            return False

    def handle_service_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Explicit user-triggered launch/stop of vision_rl_node (:8081) or mvp/approach_person.py (:8766)."""
        service = str(payload.get("service", ""))
        action = str(payload.get("action", ""))
        if service not in ("vision_rl", "mvp"):
            return {"ok": False, "error": f"unknown service {service!r}"}

        if action == "stop":
            self._stop_service(service)
            return {"ok": True}

        if action == "launch":
            # Keep vision_rl (+15 deg) and mvp (-5 deg) mutually exclusive so they don't fight over the head servo or GPU RAM.
            other = "mvp" if service == "vision_rl" else "vision_rl"
            if self._service_alive(self.mvp_url if other == "mvp" else self.vision_rl_url):
                self._stop_service(other)
            existing = self._procs.get(service)
            if existing is not None and existing.poll() is None:
                return {"ok": True, "already_running": True, "pid": existing.pid}
            if service == "vision_rl":
                if self._service_alive(self.vision_rl_url):
                    return {"ok": True, "already_running": True}
                cmd = ["ros2", "launch", "icarus", "vision_rl.launch.py", "http_port:=8081"]
            else:
                if self._service_alive(self.mvp_url):
                    return {"ok": True, "already_running": True}
                venv_py = Path.home() / "icarus" / "person_detection" / ".venv" / "bin" / "python"
                py = str(venv_py) if venv_py.exists() else sys.executable
                script = Path.home() / "icarus_demo" / "mvp" / "approach_person.py"
                if not script.exists():
                    script = REPO_ROOT / "mvp" / "approach_person.py"
                drive_flag = ["--drive"] if bool(payload.get("drive", True)) else []
                cmd = [py, str(script), *drive_flag, "--stream-host", "0.0.0.0"]
            try:
                proc = subprocess.Popen(cmd, start_new_session=True)
                self._procs[service] = proc
                self._log("system", f"Launched {service}: {' '.join(cmd)}")
                return {"ok": True, "pid": proc.pid}
            except Exception as exc:
                self._log("system", f"Failed to launch {service}: {exc}")
                return {"ok": False, "error": str(exc)}

        return {"ok": False, "error": f"unknown action {action!r}"}

    def _stop_service(self, service: str) -> None:
        proc = self._procs.pop(service, None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                proc.wait(timeout=4)
            except Exception:
                proc.kill()
        if service == "vision_rl":
            self._proxy_vision_rl("stop")
            subprocess.run(["pkill", "-SIGINT", "-f", "vision_rl_node"], check=False)
        elif service == "mvp":
            subprocess.run(["pkill", "-SIGINT", "-f", "approach_person.py"], check=False)
        self._log("system", f"Stopped {service} node.")

    def shutdown(self) -> None:
        self._stop.set()
        for svc in list(self._procs):
            self._stop_service(svc)

    def handle_distress_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action", "")
        with self.lock:
            if "finder_mode" in payload:
                self.finder_mode = str(payload["finder_mode"])
                self.head_angle_deg = -5 if self.finder_mode == "mvp" else 15
                if self._ros_node is not None:
                    self._ros_node.send_head(self.head_angle_deg)
                self._log("finder", f"Switched local finder mode to {self.finder_mode} (head {self.head_angle_deg}°).")
            if action == "start":
                self.finder_active = True
                self.person_found = False
                self.hold_progress = 0.0
                self.mvp_state = "Detection"
                self.mission_search_ticks = 0
                self._log("finder", f"Started local person search ({self.finder_mode}).")
                if self.finder_mode in ("vision_rl", "both"):
                    self._proxy_vision_rl("start")
            elif action == "stop":
                self.finder_active = False
                self.mvp_state = "Idle"
                self._log("finder", "Stopped local person search.")
                self._proxy_vision_rl("stop")
            elif action == "head":
                self.head_angle_deg = max(-25, min(35, int(payload.get("deg", 15))))
                if self._ros_node is not None:
                    self._ros_node.send_head(self.head_angle_deg)
                self._log("finder", f"Set head pitch to {self.head_angle_deg}°.")
            elif action == "simulate_person":
                self.finder_active = True
                self.mission_search_ticks = 45  # jump straight to sighting + approach
                self._log("finder", "Triggered lying-person sighting in current room.")
        return {"ok": True}

    def handle_mission_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action", "")
        if "finder_mode" in payload:
            with self.lock:
                self.finder_mode = str(payload["finder_mode"])
        if action == "start":
            with self.lock:
                self.mission_active = True
                self.mission_state = "VLM_PLANNING"
                self._log("mission", f"Started Full Tandem Mission (VLM+SLAM → {self.finder_mode}).")
            threading.Thread(
                target=self._run_mission_vlm_step,
                kwargs={
                    "use_vlm": bool(payload.get("use_vlm", True)),
                    "api_key": payload.get("api_key"),
                    "prompt": payload.get("prompt"),
                    "priority_mode": payload.get("priority_mode"),
                },
                daemon=True,
            ).start()
        elif action == "pause":
            with self.lock:
                self.mission_active = False
                self._log("mission", f"Paused mission in state {self.mission_state}.")
        elif action == "abort":
            self.cartpole.command({"type": "set_drive_robot", "enabled": False})
            with self.lock:
                self.mission_active = False
                self.mission_state = "IDLE"
                self.nav_state = "idle"
                self.goal_m = None
                self.finder_active = False
                self.mvp_state = "Idle"
                if self._ros_node is not None:
                    self._ros_node.send_skills_vel(0.0, 0.0)
                    self._ros_node.send_teleop(0.0, 0.0)
                self._log("mission", "E-STOP / Mission & Cart-Pole robot drive aborted.")
        elif action == "reset":
            with self.lock:
                self.mission_active = False
                self.mission_state = "IDLE"
                self.nav_state = "idle"
                self.goal_m = None
                self.finder_active = False
                self.person_found = False
                self.hold_progress = 0.0
                self.mvp_state = "Idle"
                self.trail_m.clear()
                self.vlm.reset_visits()
                self._log("mission", "Mission & room memory reset.")
        return {"ok": True, "mission_state": self.mission_state}

    def _run_mission_vlm_step(
        self,
        *,
        use_vlm: bool = True,
        api_key: str | None = None,
        prompt: str | None = None,
        priority_mode: str | None = None,
    ) -> None:
        res = self.handle_vlm_plan({
            "use_vlm": use_vlm,
            "api_key": api_key,
            "prompt": prompt,
            "priority_mode": priority_mode,
            "send_goal": True,
        })
        decision = res["decision"]
        with self.lock:
            if not self.mission_active:
                return
            if decision["action"] == "done" or decision["target_m"] is None:
                self.mission_state = "COMPLETE"
                self.mission_active = False
                self._log("mission", "All prioritized rooms cleared — Mission COMPLETE.")
            else:
                self.mission_target_region = decision["target_region"]
                self.mission_state = "NAVIGATING_TO_ROOM"

    # ---- Background 20 Hz Simulation / State Loop ----

    def _loop(self) -> None:
        dt = 0.05
        was_driving_cp = False
        while not self._stop.is_set():
            self.cartpole.step(dt)
            cmd_vel = self.cartpole.desired_cmd_vel()
            if self._ros_node is not None:
                if cmd_vel is not None:
                    self._ros_node.send_skills_vel(cmd_vel[0], cmd_vel[1])
                    was_driving_cp = True
                elif was_driving_cp:
                    self._ros_node.send_skills_vel(0.0, 0.0)
                    was_driving_cp = False
            self._tick_robot_and_mission(dt)
            now = time.monotonic()
            if now - self._last_health_check >= 1.5:
                self._last_health_check = now
                self._vision_rl_online = self._service_alive(self.vision_rl_url)
                self._mvp_online = self._service_alive(self.mvp_url)
            time.sleep(dt)

    def _tick_robot_and_mission(self, dt: float) -> None:
        trigger_next_vlm = False
        with self.lock:
            # 1. Simulate robot driving toward /goal_pose when not connected to live ROS
            if not self.ros_connected and self.nav_state == "navigating" and self.goal_m is not None:
                rx, ry, yaw = self.vlm.robot_m
                gx, gy = self.goal_m
                dx, dy = gx - rx, gy - ry
                dist = math.hypot(dx, dy)
                if dist < 0.14:
                    self.vlm.set_robot_pose(gx, gy, yaw)
                    self.nav_state = "reached"
                    self._log("slam", f"Arrived at waypoint ({gx:.2f}, {gy:.2f}) m.")
                    if self.mission_active and self.mission_state == "NAVIGATING_TO_ROOM":
                        self.mission_state = "LOCAL_SEARCH"
                        self.finder_active = True
                        self.person_found = False
                        self.hold_progress = 0.0
                        self.mvp_state = "Detection"
                        self.mission_search_ticks = 0
                        self._log("mission", f"Handing off {self.mission_target_region} to local finder ({self.finder_mode}).")
                else:
                    target_yaw = math.atan2(dy, dx)
                    speed = min(0.55, dist / dt)
                    nx = rx + (dx / dist) * speed * dt
                    ny = ry + (dy / dist) * speed * dt
                    self.vlm.set_robot_pose(nx, ny, target_yaw)
                    if not self.trail_m or math.hypot(nx - self.trail_m[-1][0], ny - self.trail_m[-1][1]) > 0.10:
                        self.trail_m.append([round(nx, 3), round(ny, 3)])
                        if len(self.trail_m) > 300:
                            self.trail_m = self.trail_m[-300:]

            # 2. Simulate local room search (Vision RL / MVP) when active without live ROS
            if not self.ros_connected and self.finder_active:
                self.mission_search_ticks += 1
                reg = self.vlm.regions.get(self.mission_target_region or "")
                has_victim = True if (reg is None or reg.people is None or reg.people > 0) else False

                # Rotate slowly while sweeping room
                rx, ry, yaw = self.vlm.robot_m
                if self.mission_search_ticks < 40:
                    self.vlm.set_robot_pose(rx, ry, yaw + 0.08)
                    self.prior_bins = [round(0.05 + 0.06 * abs(math.sin(self.mission_search_ticks * 0.2 + i * 0.4)), 3) for i in range(16)]
                    self.detections = []
                    self.mvp_state = "Detection"
                    self.live_reward_terms = {
                        "progress": 0.0,
                        "explore": 0.08,
                        "first_seen": 0.0,
                        "hold": 0.0,
                        "proximity": -0.01,
                        "action_rate": -0.005,
                        "time": -0.01,
                        "false_stop": 0.0,
                        "total": 0.055,
                    }
                elif has_victim and self.mission_search_ticks < 85:
                    # Target sighted and approaching
                    center_bin = 8
                    self.prior_bins = [
                        round(max(0.02, 0.88 * math.exp(-0.45 * ((i - center_bin) ** 2))), 3)
                        for i in range(16)
                    ]
                    dist_m = max(0.45, 2.2 - (self.mission_search_ticks - 40) * 0.04)
                    self.detections = [{
                        "label": "a person lying on the floor" if self.finder_mode != "mvp" else "lying_person (YOLO26s-Pose)",
                        "score": 0.86 if self.finder_mode != "mvp" else 0.91,
                        "distance_m": round(dist_m, 2),
                        "accepted": True,
                    }]
                    self.mvp_state = "Approach"
                    first_bonus = 1.0 if self.mission_search_ticks == 40 else 0.0
                    in_zone = dist_m <= 0.55
                    if in_zone:
                        self.hold_progress = min(1.0, self.hold_progress + 0.08)
                    self.live_reward_terms = {
                        "progress": round(0.0 if in_zone else 0.40, 3),
                        "explore": 0.0,
                        "first_seen": first_bonus,
                        "hold": 0.30 if in_zone else 0.0,
                        "proximity": -0.02,
                        "action_rate": -0.002,
                        "time": -0.01,
                        "false_stop": 0.0,
                        "total": round((0.0 if in_zone else 0.40) + first_bonus + (0.30 if in_zone else 0.0) - 0.032, 3),
                    }
                    if self.hold_progress >= 1.0:
                        self.person_found = True
                        self.finder_active = False
                        self.mvp_state = "Arrived"
                        self._log("finder", f"Lying person confirmed & approached in {self.mission_target_region or 'room'} (+10.0 arrival goal).")
                        if self.mission_target_region:
                            self.vlm.mark_region_visited(self.mission_target_region, distress_found=True)
                        if self.mission_active:
                            self.mission_state = "VLM_PLANNING"
                            trigger_next_vlm = True
                else:
                    # Room clear
                    self.finder_active = False
                    self.mvp_state = "Idle"
                    self._log("finder", f"Room {self.mission_target_region or 'current'} swept — no lying person found.")
                    if self.mission_target_region:
                        self.vlm.mark_region_visited(self.mission_target_region, distress_found=False)
                    if self.mission_active:
                        self.mission_state = "VLM_PLANNING"
                        trigger_next_vlm = True

        if trigger_next_vlm:
            threading.Thread(target=self._run_mission_vlm_step, kwargs={"use_vlm": True}, daemon=True).start()

    def state_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ros_connected": self.ros_connected,
                "slam": {
                    "status": self.slam_status,
                    "nav_mode": self.nav_mode,
                    "nav_state": self.nav_state,
                    "goal_m": [round(v, 3) for v in self.goal_m] if self.goal_m else None,
                    "robot_m": [round(v, 3) for v in self.vlm.robot_m],
                    "trail_m": self.trail_m[-120:],
                },
                "vlm": self.vlm.state_dict(include_map_b64=False),
                "priority_modes": PRIORITY_MODES,
                "distress": {
                    "finder_mode": self.finder_mode,
                    "active": self.finder_active,
                    "vision_rl_online": self._vision_rl_online,
                    "mvp_online": self._mvp_online,
                    "head_angle_deg": self.head_angle_deg,
                    "prior_bins": self.prior_bins,
                    "detections": self.detections,
                    "person_found": self.person_found,
                    "hold_progress": round(self.hold_progress, 2),
                    "mvp_state": self.mvp_state,
                    "live_reward_terms": self.live_reward_terms,
                    "cost_function": RL_COST_FUNCTION_SPEC,
                },
                "mission": {
                    "state": self.mission_state,
                    "active": self.mission_active,
                    "target_region": self.mission_target_region,
                },
                "cartpole": self.cartpole.state_dict(),
                "log": self.event_log[-25:],
            }


def make_handler(orch: DemoOrchestrator):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(WEB_ROOT), **kwargs)

        def log_message(self, fmt: str, *args) -> None:
            return  # quiet HTTP logs

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _proxy_http(self, target_url: str, method: str = "GET", extra_headers: dict[str, str] | None = None, stream: bool = False) -> None:
            req = urllib.request.Request(target_url, data=(b"" if method == "POST" else None), headers=extra_headers or {}, method=method)
            try:
                resp = orch._no_proxy.open(req, timeout=(4.0 if stream else 2.0))
            except urllib.error.HTTPError as err:
                body = err.read()
                self.send_response(err.code)
                self.send_header("Content-Type", err.headers.get("Content-Type", "text/plain"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception as exc:
                self._send_json({"ok": False, "offline": True, "error": str(exc), "target": target_url}, HTTPStatus.BAD_GATEWAY)
                return

            try:
                self.send_response(resp.status)
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store, no-cache")
                if not stream:
                    body = resp.read()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.end_headers()
                    while True:
                        chunk = resp.read(16384)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                resp.close()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path == "/api/state":
                self._send_json(orch.state_dict())
                return
            if path == "/proxy/vision_rl/status":
                self._proxy_http(f"{orch.vision_rl_url}/status")
                return
            if path == "/proxy/vision_rl/frame.jpg":
                self._proxy_http(f"{orch.vision_rl_url}/frame.jpg")
                return
            if path == "/proxy/mvp/status":
                self._proxy_http(f"{orch.mvp_url}/status")
                return
            if path == "/proxy/mvp/video":
                self._proxy_http(f"{orch.mvp_url}/video", stream=True)
                return
            if path == "/api/vlm/map.png":
                png = orch.vlm.render_annotated_png(scale=4)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return
            if path == "/api/camera/frame.jpg":
                src = qs.get("source", ["auto"])[0]
                jpg = orch.get_camera_jpeg(src)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return
            if path == "/api/camera/stream.mjpg":
                src = qs.get("source", ["auto"])[0]
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache")
                self.end_headers()
                try:
                    while True:
                        jpg = orch.get_camera_jpeg(src)
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                        time.sleep(0.12)  # ~8 fps, light on Jetson & Cloudflare
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            super().do_GET()

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path in ("/proxy/vision_rl/start", "/proxy/vision_rl/dry_run", "/proxy/vision_rl/stop"):
                cmd = path.rsplit("/", 1)[-1]
                self._proxy_http(f"{orch.vision_rl_url}/{cmd}", method="POST", extra_headers={"X-Icarus": "1"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"ok": False, "error": "invalid JSON"}, HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/vlm/plan":
                self._send_json(orch.handle_vlm_plan(payload))
            elif path == "/api/vlm/region":
                self._send_json(orch.handle_vlm_region(payload))
            elif path == "/api/slam/goal":
                self._send_json(orch.handle_slam_goal(payload))
            elif path == "/api/slam/teleop":
                self._send_json(orch.handle_slam_teleop(payload))
            elif path == "/api/slam/reset":
                self._send_json(orch.handle_slam_reset())
            elif path == "/api/distress/command":
                self._send_json(orch.handle_distress_command(payload))
            elif path == "/api/mission/command":
                self._send_json(orch.handle_mission_command(payload))
            elif path == "/api/cartpole/command":
                res = orch.cartpole.command(payload)
                if payload.get("type") in ("set_drive_robot", "kick", "reset"):
                    orch._log("cartpole", f"Command {payload.get('type')}: {payload}")
                self._send_json(res)
            elif path == "/api/service/control":
                self._send_json(orch.handle_service_control(payload))
            else:
                self._send_json({"ok": False, "error": f"unknown endpoint {path}"}, HTTPStatus.NOT_FOUND)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Icarus Unified Demo Hub Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--ros", action="store_true", help="Attach to live ROS 2 graph if available")
    parser.add_argument("--cartpole-url", default=os.environ.get("CARTPOLE_WEB_URL", ""), help="Optional live mjwarp/web_ui.py URL (e.g. http://localhost:8080)")
    parser.add_argument("--vision-rl-url", default=os.environ.get("VISION_RL_URL", "http://127.0.0.1:8081"), help="Live vision_rl_node URL (default: http://127.0.0.1:8081)")
    parser.add_argument("--mvp-url", default=os.environ.get("MVP_URL", "http://127.0.0.1:8766"), help="Live mvp/approach_person.py MJPEG URL (default: http://127.0.0.1:8766)")
    args, _ = parser.parse_known_args(argv)

    orch = DemoOrchestrator(
        enable_ros=args.ros,
        cartpole_url=args.cartpole_url or None,
        vision_rl_url=args.vision_rl_url or None,
        mvp_url=args.mvp_url or None,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(orch))
    print(f"Icarus Demo Hub listening on http://{args.host}:{args.port} (ROS={args.ros}, VLM key={'set' if os.environ.get('ANTHROPIC_API_KEY') else 'not set'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        orch.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
