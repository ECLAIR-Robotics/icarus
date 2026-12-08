"""ROS 2 interface for one simulated MARS, with the same topics, frames and rates as
Innate's sim driver (mars_sim_driver/node.py), so Nav2, SLAM and skills run unchanged.
robot_state_publisher supplies the URDF's static frames; see sim.launch.py."""

import json
import math
import queue
import socket
import struct
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Quaternion, Transform, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import ColorRGBA, Float64MultiArray, Header, Int32
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

import _driver_pkg  # noqa: F401 -- puts mars_sim_driver on sys.path
from attribution import ACTIONS, CHANNELS, contributions
from mars_sim_driver.constants import CAMERA_CX, CAMERA_CY, CAMERA_FX, CAMERA_FY, CAMERA_HEIGHT, CAMERA_WIDTH
from pole import ACTION_DIM, BASE_SPEED_SCALE, HISTORY, OBS_DIM, N_SUBSTEPS, POLE_LENGTH, POLE_PIVOT_Z, POLE_RADIUS, tilt_radians
from robot_env import ARM_JOINTS, DRIVEN_JOINTS, HEAD_CAMERA, LIDAR_RAYS, WRIST_CAMERA
import web_ui
from warp_env import MarsWarpEnv

ODOM_HZ = 30.0
JOINT_STATE_HZ = 30.0
SCAN_HZ = 6.0
HEAD_CAMERA_HZ = 10.0
WRIST_CAMERA_HZ = 6.0
DEPTH_HZ = 8.0
POLE_MARKER_HZ = 30.0
ATTRIBUTION_HZ = 15.0
# Smoothing so the bars are readable, and the bar height (m) that the largest recent contribution maps to.
ATTRIBUTION_SMOOTHING = 0.3
ATTRIBUTION_BAR_MAX_M = 0.5
ATTRIBUTION_MIN_SCALE = 0.05  # floor on the normaliser so noise doesn't fill the chart when idle
ATTRIBUTION_UDP_PORT = 9871
ATTRIBUTION_ACTION_COLORS = ((0.15, 0.65, 0.95), (0.85, 0.25, 0.7))

CMD_VEL_TIMEOUT_S = 0.5
# A push lasts this long after its last /pole_push message, so a held Teleop button pushes continuously
# and a single Publish-panel message is a short shove. Forces (N) are clamped to MAX_PUSH_N.
PUSH_HOLD_S = 0.25
MAX_PUSH_N = 0.2
# Default size of a /pole_push "kick": the pole is swung this far (degrees) toward the pushed direction, a much
# bigger and more obvious disturbance than a force. The policy recovers about 10 degrees reliably; 0 uses forces.
PUSH_TILT_DEG = 10.0
# Past this tilt (rad) a world counts as fallen and resets, so a big kick isn't reset the moment it lands.
KICK_FALL_TILT = 1.2
# The browser control panel (web_ui.py); 0 turns it off. Its sliders go up to these limits.
WEB_PORT = 8080
WEB_MAX_KICK_DEG = 45.0
WEB_MAX_PUSH_N = 3.0
LIDAR_RANGE_MIN, LIDAR_RANGE_MAX = 0.15, 12.0
# The real stereo depth pipeline only reports this band; outside it pixels are 0 (invalid).
DEPTH_MIN_M, DEPTH_MAX_M = 0.25, 2.0

HEAD_FRAME = "camera_optical_frame"
WRIST_FRAME = "arm_camera_link"


def load_policy(path: str):
    """The deterministic actor from a train_ppo.py checkpoint, on the CPU."""
    import torch

    from policy import CartPoleActorCritic

    # Checkpoints from before the config was saved as a dict pickled PPOConfig as __main__.PPOConfig
    # (train_ppo.py ran as a script), so make that name resolvable while loading.
    import __main__

    from train_ppo import PPOConfig

    if not hasattr(__main__, "PPOConfig"):
        __main__.PPOConfig = PPOConfig
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    # The first layer's width is OBS_DIM * history, so the history length comes from the weights.
    width = checkpoint["policy"]["actor.0.weight"].shape[1]
    if width % OBS_DIM:
        raise ValueError(
            f"{path} takes {width} inputs, which is not a multiple of the current observation "
            f"size ({OBS_DIM}): it was trained with a different observation. Retrain it with train_ppo.py."
        )
    history = width // OBS_DIM
    policy = CartPoleActorCritic(history=history)
    policy.load_state_dict(checkpoint["policy"])
    return policy.eval(), history


def default_gateway() -> str:
    """The container's default route, which on Docker is the host."""
    with open("/proc/net/route") as routes:
        for line in routes.readlines()[1:]:
            fields = line.split()
            if fields[1] == "00000000":
                return socket.inet_ntoa(struct.pack("<L", int(fields[2], 16)))
    return "127.0.0.1"


def vector3(values: np.ndarray) -> Vector3:
    x, y, z = values
    return Vector3(x=x, y=y, z=z)


def image_msg(pixels: np.ndarray, encoding: str, header: Header) -> Image:
    # Built by hand: cv_bridge needs OpenCV and numpy<2, neither of which this environment has.
    height, width = pixels.shape[:2]
    return Image(
        header=header, height=height, width=width, encoding=encoding, step=pixels.strides[0], data=pixels.tobytes()
    )


def head_camera_info(header: Header) -> CameraInfo:
    return CameraInfo(
        header=header,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        distortion_model="plumb_bob",
        d=[0.0] * 5,
        k=[CAMERA_FX, 0.0, CAMERA_CX, 0.0, CAMERA_FY, CAMERA_CY, 0.0, 0.0, 1.0],
        r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p=[CAMERA_FX, 0.0, CAMERA_CX, 0.0, 0.0, CAMERA_FY, CAMERA_CY, 0.0, 0.0, 0.0, 1.0, 0.0],
    )


class MarsSimBridge(Node):
    def __init__(self) -> None:
        super().__init__("mars_warp_sim")
        policy_path = self.declare_parameter("policy", "").value
        self._policy, history = load_policy(policy_path) if policy_path else (None, HISTORY)
        self.env = MarsWarpEnv(
            cameras=True, pole=bool(policy_path) or self.declare_parameter("pole", False).value, history=history
        )
        self._pole_obs = self.env.pole_observation() if self._policy else None

        # Warp JIT-compiles each kernel the first time it actually runs, printing one
        # "...(compiled)" line per kernel -- there's no single signal for "all done" from Warp
        # itself, so force every kernel this node uses to compile right now, up front, instead
        # of however it happens to spread across the first few ticks of the real control loop.
        print("Compiling MJWarp CUDA kernels (first run only; can take a couple of minutes)...", flush=True)
        self.env.step()
        self.env.render()
        if self._policy:
            self.env.pole_step(np.zeros((1, ACTION_DIM)), sensors=True)
            self.env.reset()
            self._pole_obs = self.env.pole_observation()
        print("MJWarp ready -- kernel compilation done.", flush=True)

        self.state = self.env.snapshot()
        self._last_cmd_vel = self.get_clock().now()
        # snapshot() refills the same MjData every step, so the viewer always shows the latest
        # state. Imported lazily: mujoco.viewer pulls in glfw at import time, a GUI-only
        # dependency the headless path (the common case) shouldn't need installed at all.
        self._viewer = None
        if self.declare_parameter("viewer", False).value:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.env.mj_model, self.state)

        self._tf = TransformBroadcaster(self)
        self._odom_pub = self.create_publisher(Odometry, "/odom", 1)
        self._joint_states_pub = self.create_publisher(JointState, "/joint_states", 1)
        self._arm_state_pub = self.create_publisher(JointState, "/mars/arm/state", 1)
        self._scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self._head_pub = self.create_publisher(Image, "/mars/main_camera/left/image_raw", qos_profile_sensor_data)
        self._head_info_pub = self.create_publisher(CameraInfo, "/mars/main_camera/left/camera_info", 10)
        self._depth_pub = self.create_publisher(
            Image, "/mars/main_camera/depth/image_rect_raw", qos_profile_sensor_data
        )
        self._wrist_pub = self.create_publisher(Image, "/mars/arm/image_raw", qos_profile_sensor_data)

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 1)
        self.create_subscription(Float64MultiArray, "/mars/arm/commands", self._on_arm_command, qos_profile_sensor_data)
        self.create_subscription(Int32, "/mars/head/set_position", self._on_head_position, 10)

        if self._policy:
            # The policy was trained on 10 ms commands; it drives the base, so /cmd_vel is ignored.
            self.create_timer(N_SUBSTEPS * self.env.mj_model.opt.timestep, self._policy_step)
        else:
            self.create_timer(self.env.control_period, self._step)
        self.create_timer(1.0 / ODOM_HZ, self._publish_odom)
        self.create_timer(1.0 / JOINT_STATE_HZ, self._publish_joint_states)
        self.create_timer(1.0 / SCAN_HZ, self._publish_scan)
        self.create_timer(1.0 / HEAD_CAMERA_HZ, self._publish_head_camera)
        self.create_timer(1.0 / WRIST_CAMERA_HZ, self._publish_wrist_camera)
        self.create_timer(1.0 / DEPTH_HZ, self._publish_depth)
        if self.env.pole:
            # The pole isn't in the URDF robot_state_publisher serves, so draw it as a marker.
            self._pole_pub = self.create_publisher(Marker, "/pole_marker", 1)
            self.create_timer(1.0 / POLE_MARKER_HZ, self._publish_pole_marker)
        if self._policy:
            # Bars for how much each policy input pushes each action; see attribution.py.
            self._attribution = np.zeros((len(ACTIONS), len(CHANNELS)))
            self._attribution_scale = ATTRIBUTION_MIN_SCALE
            self._last_action = np.zeros(ACTION_DIM)
            self._push = (0.0, 0.0)
            self._last_push = self.get_clock().now()
            self._push_tilt = math.radians(self.declare_parameter("push_tilt_deg", PUSH_TILT_DEG).value)
            web_port = self.declare_parameter("web_port", WEB_PORT).value
            if self._push_tilt > 0.0 or web_port:
                self.env.fall_tilt = KICK_FALL_TILT
            # The web panel's commands are queued by its threads and run on this node's thread, so the
            # simulation is only ever touched from one place.
            self._web_commands: queue.SimpleQueue = queue.SimpleQueue()
            self._falls = 0
            self._steps = 0
            self._rate, self._rate_n, self._rate_t = 0.0, 0, time.monotonic()
            self._scene = web_ui.describe_scene(self.env.mj_model)
            self._base_body = self.env.mj_model.body("robot_base_link").id
            self._update_view_poses()
            self._web_server = (
                web_ui.serve(web_port, self._web_state, self._web_commands.put, self._scene) if web_port else None
            )
            if self._web_server is not None:
                print(f"Web control panel: http://localhost:{web_port}", flush=True)
            self.create_subscription(Twist, "/pole_push", self._on_pole_push, 1)
            # The container has no display, so live_attribution.py on the host plots from these packets.
            host = self.declare_parameter("attribution_host", "").value or default_gateway()
            port = self.declare_parameter("attribution_port", ATTRIBUTION_UDP_PORT).value
            self._attribution_addr = (host, port)
            self._attribution_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._attribution_pub = self.create_publisher(Float64MultiArray, "/policy/attribution", 1)
            self._attribution_bars_pub = self.create_publisher(MarkerArray, "/policy/attribution_bars", 1)
            self.create_timer(1.0 / ATTRIBUTION_HZ, self._publish_attribution)

    def destroy_node(self) -> None:
        if self._viewer is not None:
            self._viewer.close()  # its render thread would otherwise keep the process alive
        if getattr(self, "_web_server", None) is not None:
            self._web_server.shutdown()
        super().destroy_node()

    def _header(self, frame_id: str) -> Header:
        return Header(stamp=self.get_clock().now().to_msg(), frame_id=frame_id)

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.env.drive(msg.linear.x, msg.angular.z)
        self._last_cmd_vel = self.get_clock().now()

    def _on_pole_push(self, msg: Twist) -> None:
        """Which way to push the pole, in the base frame: linear.x forward, and angular.z or linear.y to the
        left (the Foxglove Teleop panel's left/right arrows send angular.z). With push_tilt_deg > 0 the
        pole is swung that far that way; otherwise the values are Newtons."""
        forward = float(np.clip(msg.linear.x, -MAX_PUSH_N, MAX_PUSH_N))
        left = float(np.clip(msg.linear.y + msg.angular.z, -MAX_PUSH_N, MAX_PUSH_N))
        now = self.get_clock().now()
        if self._push_tilt > 0.0:
            # One kick per press: a held button repeats messages within PUSH_HOLD_S and doesn't re-kick.
            fresh = (now - self._last_push).nanoseconds >= PUSH_HOLD_S * 1e9
            self._last_push = now
            if fresh and (forward or left):
                self.env.kick_pole(self._push_tilt, forward, left)
            return
        self._push = (forward, left)
        self._last_push = now

    def _on_arm_command(self, msg: Float64MultiArray) -> None:
        self.env.set_arm(np.asarray(msg.data[: len(ARM_JOINTS)]))

    def _on_head_position(self, msg: Int32) -> None:
        self.env.set_head(math.radians(msg.data))

    def _policy_step(self) -> None:
        import torch

        with torch.no_grad():
            action = self._policy(torch.as_tensor(self._pole_obs, dtype=torch.float32)).numpy()
        self._last_action = action[0]
        while not self._web_commands.empty():
            self._run_web_command(self._web_commands.get_nowait())
        held = (self.get_clock().now() - self._last_push).nanoseconds < PUSH_HOLD_S * 1e9
        self.env.push(*(self._push if held else (0.0, 0.0)))
        self._pole_obs, _, done = self.env.pole_step(action, sensors=True)  # resets itself if the pole falls
        self._falls += int(done[0])
        self._steps += 1
        self.state = self.env.snapshot()
        self._update_view_poses()
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def _update_view_poses(self) -> None:
        """World poses of the robot's visible geoms, replaced whole each step for the web view's threads."""
        ids = self._scene.geom_ids
        poses = np.concatenate([self.state.geom_xpos[ids], self.state.geom_xmat[ids].reshape(-1, 9)], axis=1)
        self._view_poses = np.round(poses, 4).tolist()
        self._view_base = np.round(self.state.xpos[self._base_body], 4).tolist()

    def _run_web_command(self, command: dict) -> None:
        """A command from the browser panel; its values are untrusted, so anything malformed is dropped."""
        try:
            kind = command["type"]
            if kind == "reset":
                self.env.reset()
                self._pole_obs = self.env.pole_observation()
                return
            forward, left = float(command["forward"]), float(command["left"])
            if not (math.isfinite(forward) and math.isfinite(left)):
                return
            if kind == "kick":
                tilt = math.radians(float(np.clip(float(command["deg"]), 0.0, WEB_MAX_KICK_DEG)))
                if forward or left:
                    self.env.kick_pole(tilt, forward, left)
            elif kind == "push":
                limit = WEB_MAX_PUSH_N
                self._push = (float(np.clip(forward, -limit, limit)), float(np.clip(left, -limit, limit)))
                self._last_push = self.get_clock().now()
        except (KeyError, TypeError, ValueError):
            return

    def _sim_rate(self) -> float:
        """Policy steps per second over the last second or so (100 is real time). Called from web threads;
        a race between them only costs one slightly stale reading."""
        now = time.monotonic()
        elapsed = now - self._rate_t
        if elapsed >= 1.0:
            self._rate = (self._steps - self._rate_n) / elapsed
            self._rate_t, self._rate_n = now, self._steps
        return self._rate

    def _web_state(self) -> dict:
        """What the browser panel shows. Called from its threads, so it only reads values the policy
        step replaces whole (never mutates in place)."""
        last = self._pole_obs[0, -OBS_DIM:]
        return {
            "tilt_deg": float(np.degrees(tilt_radians(last[None])[0])),
            "axis": [float(last[0]), float(last[1])],
            "forward_mps": float(last[5] * BASE_SPEED_SCALE),
            "action": [float(a) for a in self._last_action],
            "falls": self._falls,
            "sim_hz": self._sim_rate(),
            "poses": self._view_poses,
            "base": self._view_base,
        }

    def _step(self) -> None:
        if (self.get_clock().now() - self._last_cmd_vel).nanoseconds > CMD_VEL_TIMEOUT_S * 1e9:
            self.env.drive(0.0, 0.0)  # a stale cmd_vel stops the base, like the real base watchdog
        self.env.step()
        self.state = self.env.snapshot()
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def _publish_odom(self) -> None:
        x, y, z = self.state.sensor("odom_pos").data
        qw, qx, qy, qz = self.state.sensor("odom_quat").data
        rotation = Quaternion(x=qx, y=qy, z=qz, w=qw)
        header = self._header("odom")

        odom = Odometry(header=header, child_frame_id="base_link")
        odom.pose.pose = Pose(position=Point(x=x, y=y, z=z), orientation=rotation)
        odom.twist.twist = Twist(
            linear=vector3(self.state.sensor("odom_linear_vel").data),
            angular=vector3(self.state.sensor("odom_angular_vel").data),
        )
        self._odom_pub.publish(odom)
        transform = Transform(translation=Vector3(x=x, y=y, z=z), rotation=rotation)
        self._tf.sendTransform(TransformStamped(header=header, child_frame_id="base_link", transform=transform))

    def _publish_pole_marker(self) -> None:
        """The pole as a cylinder in base_link: the ball joint's quaternion is relative to it."""
        qw, qx, qy, qz = self.state.joint("robot_pole").qpos
        axis = np.array(
            [2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)]
        )
        centre = np.array([0.0, 0.0, POLE_PIVOT_Z]) + 0.5 * POLE_LENGTH * axis
        marker = Marker(header=self._header("base_link"), ns="pole", id=0, type=Marker.CYLINDER, action=Marker.ADD)
        marker.pose = Pose(position=Point(x=centre[0], y=centre[1], z=centre[2]), orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))
        marker.scale = Vector3(x=2.0 * POLE_RADIUS, y=2.0 * POLE_RADIUS, z=POLE_LENGTH)
        marker.color = ColorRGBA(r=0.95, g=0.45, b=0.1, a=1.0)
        self._pole_pub.publish(marker)

    def _publish_attribution(self) -> None:
        fresh = contributions(self._policy, self._pole_obs[0])
        self._attribution += ATTRIBUTION_SMOOTHING * (fresh - self._attribution)
        # Slow-decaying peak, so bar heights are comparable over time rather than renormalised each frame.
        peak = float(np.abs(self._attribution).max())
        self._attribution_scale = max(ATTRIBUTION_MIN_SCALE, peak, 0.995 * self._attribution_scale)

        packet = {
            "t": self.get_clock().now().nanoseconds * 1e-9,
            "attribution": self._attribution.tolist(),
            "tilt_deg": float(np.degrees(tilt_radians(self._pole_obs[:, -OBS_DIM:])[0])),
            "action": self._last_action.tolist(),
        }
        try:
            self._attribution_sock.sendto(json.dumps(packet).encode(), self._attribution_addr)
        except OSError:
            pass  # nobody is listening, or the host is unreachable; the plot is optional

        # Row-major: [forward channels..., turn channels...], plottable as /policy/attribution.data[i].
        self._attribution_pub.publish(Float64MultiArray(data=self._attribution.ravel().tolist()))

        # The chart floats beside the robot: one group per channel along x, signed bars up/down from a baseline.
        header = self._header("base_link")
        baseline_z, spacing, bar_width, y = 0.8, 0.14, 0.05, 1.0
        markers = [Marker(header=header, ns="attribution_axis", id=0, type=Marker.CUBE, action=Marker.ADD)]
        axis = markers[0]
        axis.pose.position = Point(x=0.0, y=y, z=baseline_z)
        axis.scale = Vector3(x=spacing * len(CHANNELS), y=0.01, z=0.004)
        axis.color = ColorRGBA(r=0.7, g=0.7, b=0.7, a=0.8)
        for action_index, action in enumerate(ACTIONS):
            r, g, b = ATTRIBUTION_ACTION_COLORS[action_index]
            for channel_index, channel in enumerate(CHANNELS):
                value = self._attribution[action_index, channel_index] / self._attribution_scale
                height = value * ATTRIBUTION_BAR_MAX_M
                x = (channel_index - 0.5 * (len(CHANNELS) - 1)) * spacing + (action_index - 0.5) * bar_width
                bar = Marker(
                    header=header, ns=f"bar_{action}", id=channel_index, type=Marker.CUBE, action=Marker.ADD
                )
                bar.pose.position = Point(x=x, y=y, z=baseline_z + 0.5 * height)
                bar.scale = Vector3(x=bar_width, y=bar_width, z=max(abs(height), 1e-3))
                bar.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
                markers.append(bar)
        for channel_index, channel in enumerate(CHANNELS):
            label = Marker(header=header, ns="attribution_label", id=channel_index, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            label.pose.position = Point(
                x=(channel_index - 0.5 * (len(CHANNELS) - 1)) * spacing, y=y, z=baseline_z - ATTRIBUTION_BAR_MAX_M - 0.06
            )
            label.scale.z = 0.04
            label.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            label.text = channel
            markers.append(label)
        legend = Marker(header=header, ns="attribution_legend", id=0, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
        legend.pose.position = Point(x=0.0, y=y, z=baseline_z + ATTRIBUTION_BAR_MAX_M + 0.1)
        legend.scale.z = 0.05
        legend.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        legend.text = "policy input -> action  (blue: forward, magenta: turn)"
        markers.append(legend)
        self._attribution_bars_pub.publish(MarkerArray(markers=markers))

    def _publish_joint_states(self) -> None:
        positions = [float(self.state.sensor(f"{name}_pos").data[0]) for name in DRIVEN_JOINTS]
        velocities = [float(self.state.sensor(f"{name}_vel").data[0]) for name in DRIVEN_JOINTS]
        header = self._header("")
        self._joint_states_pub.publish(
            JointState(header=header, name=DRIVEN_JOINTS, position=positions, velocity=velocities)
        )
        arm = slice(len(ARM_JOINTS))  # DRIVEN_JOINTS starts with the arm joints
        self._arm_state_pub.publish(JointState(header=header, name=ARM_JOINTS, position=positions[arm]))

    def _publish_scan(self) -> None:
        ranges = self.state.sensordata[self.env.lidar_slice]
        increment = 2 * math.pi / LIDAR_RAYS
        self._scan_pub.publish(
            LaserScan(
                header=self._header("base_laser"),
                angle_min=-math.pi,
                angle_max=math.pi - increment,
                angle_increment=increment,
                scan_time=1.0 / SCAN_HZ,
                range_min=LIDAR_RANGE_MIN,
                range_max=LIDAR_RANGE_MAX,
                # A rangefinder reports -1 for no hit; LaserScan's convention is +inf (REP 117).
                ranges=np.where((ranges < 0) | (ranges > LIDAR_RANGE_MAX), np.inf, ranges).tolist(),
            )
        )

    def _publish_head_camera(self) -> None:
        header = self._header(HEAD_FRAME)
        self._head_info_pub.publish(head_camera_info(header))
        if self._head_pub.get_subscription_count() == 0:
            return
        self.env.render()
        self._head_pub.publish(image_msg(self.env.rgb(HEAD_CAMERA)[0], "rgb8", header))

    def _publish_wrist_camera(self) -> None:
        if self._wrist_pub.get_subscription_count() == 0:
            return
        self.env.render()
        self._wrist_pub.publish(image_msg(self.env.rgb(WRIST_CAMERA)[0], "rgb8", self._header(WRIST_FRAME)))

    def _publish_depth(self) -> None:
        if self._depth_pub.get_subscription_count() == 0:
            return
        self.env.render()
        depth = self.env.depth(HEAD_CAMERA)[0]
        in_band = (depth >= DEPTH_MIN_M) & (depth <= DEPTH_MAX_M)  # NaN compares False
        millimetres = np.where(in_band, depth * 1000.0, 0.0).astype(np.uint16)
        self._depth_pub.publish(image_msg(millimetres, "16UC1", self._header(HEAD_FRAME)))


def main() -> None:
    rclpy.init()
    bridge = MarsSimBridge()
    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        bridge.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
