"""ROS 2 interface for one simulated MARS, with the same topics, frames and rates as
Innate's sim driver (mars_sim_driver/node.py), so Nav2, SLAM and skills run unchanged.
robot_state_publisher supplies the URDF's static frames; see sim.launch.py."""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, Quaternion, Transform, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import ColorRGBA, Float64MultiArray, Header, Int32
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker

import _driver_pkg  # noqa: F401 -- puts mars_sim_driver on sys.path
from mars_sim_driver.constants import CAMERA_CX, CAMERA_CY, CAMERA_FX, CAMERA_FY, CAMERA_HEIGHT, CAMERA_WIDTH
from pole import ACTION_DIM, HISTORY, OBS_DIM, N_SUBSTEPS, POLE_LENGTH, POLE_PIVOT_Z, POLE_RADIUS
from robot_env import ARM_JOINTS, DRIVEN_JOINTS, HEAD_CAMERA, LIDAR_RAYS, WRIST_CAMERA
from warp_env import MarsWarpEnv

ODOM_HZ = 30.0
JOINT_STATE_HZ = 30.0
SCAN_HZ = 6.0
HEAD_CAMERA_HZ = 10.0
WRIST_CAMERA_HZ = 6.0
DEPTH_HZ = 8.0
POLE_MARKER_HZ = 30.0

CMD_VEL_TIMEOUT_S = 0.5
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

    def destroy_node(self) -> None:
        if self._viewer is not None:
            self._viewer.close()  # its render thread would otherwise keep the process alive
        super().destroy_node()

    def _header(self, frame_id: str) -> Header:
        return Header(stamp=self.get_clock().now().to_msg(), frame_id=frame_id)

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.env.drive(msg.linear.x, msg.angular.z)
        self._last_cmd_vel = self.get_clock().now()

    def _on_arm_command(self, msg: Float64MultiArray) -> None:
        self.env.set_arm(np.asarray(msg.data[: len(ARM_JOINTS)]))

    def _on_head_position(self, msg: Int32) -> None:
        self.env.set_head(math.radians(msg.data))

    def _policy_step(self) -> None:
        import torch

        with torch.no_grad():
            action = self._policy(torch.as_tensor(self._pole_obs, dtype=torch.float32)).numpy()
        self._pole_obs, _, _ = self.env.pole_step(action, sensors=True)  # resets itself if the pole falls
        self.state = self.env.snapshot()
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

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
