"""Lifecycle-compatible mapper for Innate's existing navigation mode manager."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import rclpy
from ament_index_python.packages import get_package_prefix
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException, TransformListener

if TYPE_CHECKING:
    from rclpy.lifecycle import State


class MappingAdapter(LifecycleNode):
    def __init__(self) -> None:
        super().__init__("slam_toolbox")
        defaults = {
            "rgb_topic": "/mars/main_camera/left/image_rect_color",
            "depth_topic": "/mars/main_camera/depth/image_rect_raw",
            "camera_info_topic": "/mars/main_camera/left/camera_info",
            "scan_topic": "/scan",
            "odom_topic": "/odom",
            "base_frame": "base_link",
            "config_file": "",
            "database_root": "",
            "startup_timeout": 10.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.child: subprocess.Popen | None = None
        self.child_started = 0.0
        self.session: Path | None = None
        self.log = None
        self.frames: dict = {}
        self.map_seen = False
        self.last_map_tf = -float("inf")
        self.static_map_tf = False
        self.group = ReentrantCallbackGroup()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        for name, message in [
            ("rgb", Image),
            ("depth", Image),
            ("camera_info", CameraInfo),
            ("scan", LaserScan),
            ("odom", Odometry),
        ]:
            self.create_subscription(
                message,
                self.value(name + "_topic"),
                lambda msg, key=name: self.receive(key, msg),
                qos_profile_sensor_data,
                callback_group=self.group,
            )
        self.create_subscription(
            TFMessage,
            "/tf_static",
            self.receive_static_tf,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self.group,
        )
        self.create_subscription(
            String, "/nav/map_saved", self.record_save, 10, callback_group=self.group
        )
        self.create_subscription(
            TFMessage,
            "/tf",
            self.receive_tf,
            qos_profile_sensor_data,
            callback_group=self.group,
        )
        self.create_subscription(
            OccupancyGrid,
            "/map",
            self.receive_map,
            QoSProfile(depth=1),
            callback_group=self.group,
        )
        self.create_timer(
            0.5, self.check_child, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )

    def value(self, name: str) -> Any:
        return self.get_parameter(name).value

    def receive(self, key: str, msg: object) -> None:
        self.frames[key] = (msg, time.monotonic())

    def receive_tf(self, msg: TFMessage) -> None:
        if any(
            t.header.frame_id.lstrip("/") == "map"
            and t.child_frame_id.lstrip("/") == "odom"
            for t in msg.transforms
        ):
            self.last_map_tf = time.monotonic()

    def receive_map(self, msg: OccupancyGrid) -> None:
        if self.child is not None and msg.info.width > 0 and msg.info.height > 0:
            self.map_seen = True

    def receive_static_tf(self, msg: TFMessage) -> None:
        if any(
            t.header.frame_id.lstrip("/") == "map"
            and t.child_frame_id.lstrip("/") == "odom"
            for t in msg.transforms
        ):
            self.static_map_tf = True

    def record_save(self, msg: String) -> None:
        if self.child is not None and self.session is not None:
            with (self.session / "occupancy-saves.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({"event": msg.data, "received": time.time()}) + "\n"
                )

    def sensor_error(self) -> str:
        if set(self.frames) != {"rgb", "depth", "camera_info", "scan", "odom"}:
            return "Missing RGB, depth, camera calibration, scan or odometry"
        if any(
            time.monotonic() - received > 1.0 for _, received in self.frames.values()
        ):
            return "Sensor stream stalled"
        rgb, depth, info, scan, odom = (
            self.frames[key][0]
            for key in ("rgb", "depth", "camera_info", "scan", "odom")
        )
        if (rgb.width, rgb.height) != (depth.width, depth.height) or (
            rgb.width,
            rgb.height,
        ) != (info.width, info.height):
            return "RGB, depth and calibration dimensions differ"
        if (
            rgb.header.frame_id != depth.header.frame_id
            or rgb.header.frame_id != info.header.frame_id
        ):
            return "Registered RGB/depth/calibration must share an optical frame"
        if depth.encoding not in ("16UC1", "32FC1") or info.p[0] <= 0 or info.p[5] <= 0:
            return "Missing metric depth or rectified camera intrinsics"
        stamps = [
            Time.from_msg(msg.header.stamp).nanoseconds
            for msg in (rgb, depth, scan, odom)
        ]
        now = self.get_clock().now().nanoseconds
        if max(stamps) - min(stamps) > 80_000_000 or any(
            abs(now - stamp) > 1_000_000_000 for stamp in stamps
        ):
            return "Sensor timestamps do not match the selected clock/synchronization window"
        try:
            self.buffer.lookup_transform(
                self.value("base_frame"), rgb.header.frame_id, Time()
            )
            self.buffer.lookup_transform(
                self.value("base_frame"), scan.header.frame_id, Time()
            )
            self.buffer.lookup_transform("odom", self.value("base_frame"), Time())
        except TransformException:
            return "Missing camera, laser or odometry TF"
        return ""

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        config, root = (
            Path(self.value("config_file")),
            Path(self.value("database_root")),
        )
        if (
            not config.is_file()
            or not self.value("database_root")
            or not root.is_absolute()
        ):
            self.get_logger().error(
                "Provide a mapper config and absolute writable database_root"
            )
            return TransitionCallbackReturn.FAILURE
        if (
            sum(
                name == "slam_toolbox" and namespace == "/"
                for name, namespace in self.get_node_names_and_namespaces()
            )
            != 1
        ):
            self.get_logger().error(
                "Duplicate /slam_toolbox nodes; stop the stock navigation launch first"
            )
            return TransitionCallbackReturn.FAILURE
        self.executable = (
            Path(get_package_prefix("rtabmap_slam")) / "lib/rtabmap_slam/rtabmap"
        )
        if not self.executable.is_file():
            return TransitionCallbackReturn.FAILURE
        root.mkdir(parents=True, exist_ok=True)
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        if self.static_map_tf:
            self.get_logger().error(
                "A static map → odom exists; remove it before mapping"
            )
            return TransitionCallbackReturn.FAILURE
        deadline = time.monotonic() + self.value("startup_timeout")
        quiet_start = time.monotonic()
        error = "Waiting for sensors and previous TF owner to stop"
        while time.monotonic() < deadline:
            error = self.sensor_error()
            if (
                not error
                and time.monotonic() - max(quiet_start, self.last_map_tf) > 2.0
            ):
                break
            time.sleep(0.05)
        else:
            self.get_logger().error(
                error or "Another mapper/localizer is publishing map → odom"
            )
            return TransitionCallbackReturn.FAILURE
        self.session = Path(self.value("database_root")) / uuid4().hex
        self.session.mkdir()
        shutil.copyfile(self.value("config_file"), self.session / "mapper.yaml")
        (self.session / "session.json").write_text(
            json.dumps(
                {
                    "started": time.time(),
                    "parameters": {
                        name: self.value(name)
                        for name in (
                            "rgb_topic",
                            "depth_topic",
                            "camera_info_topic",
                            "scan_topic",
                            "odom_topic",
                            "base_frame",
                            "use_sim_time",
                        )
                    },
                },
                indent=2,
            )
            + "\n"
        )
        self.log = (self.session / "rtabmap.log").open("w")
        command = [
            str(self.executable),
            "--ros-args",
            "-r",
            "__node:=rtabmap",
            "--params-file",
            self.value("config_file"),
            "-p",
            f"use_sim_time:={str(self.get_parameter('use_sim_time').value).lower()}",
            "-p",
            f"frame_id:={self.value('base_frame')}",
            "-p",
            f"database_path:={self.session / 'rtabmap.db'}",
        ]
        for source, key in [
            ("rgb/image", "rgb"),
            ("depth/image", "depth"),
            ("rgb/camera_info", "camera_info"),
            ("scan", "scan"),
            ("odom", "odom"),
        ]:
            command += ["-r", f"{source}:={self.value(key + '_topic')}"]
        self.map_seen = False
        started = time.monotonic()
        self.child_started = started
        self.child = subprocess.Popen(
            command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        while time.monotonic() < deadline:
            if self.child.poll() is not None:
                break
            if self.map_seen and self.last_map_tf > started:
                self.get_logger().info(f"RTAB-Map active; database: {self.session}")
                return TransitionCallbackReturn.SUCCESS
            time.sleep(0.05)
        self.stop_child(timeout=3.0)
        self.get_logger().error(
            f"RTAB-Map did not produce a map and TF; inspect {self.session}"
        )
        return TransitionCallbackReturn.FAILURE

    def stop_child(self, timeout: float = 12.0) -> None:
        if self.child is not None:
            if self.child.poll() is None:
                try:
                    os.killpg(self.child.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    self.child.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid, signal.SIGKILL)
                    self.child.wait()
                    self.get_logger().error(
                        "Forced mapper shutdown; database may lack its last updates"
                    )
            self.child = None
        if self.log is not None:
            self.log.close()
            self.log = None

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.stop_child()
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.stop_child()
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.stop_child()
        return TransitionCallbackReturn.SUCCESS

    def check_child(self) -> None:
        if self.child is None:
            return
        if time.monotonic() - self.child_started < self.value("startup_timeout"):
            return
        stalled = self.child is not None and any(
            time.monotonic() - received > 3.0 for _, received in self.frames.values()
        )
        stalled = stalled or (
            self.child is not None and time.monotonic() - self.last_map_tf > 3.0
        )
        if self.child is not None and (self.child.poll() is not None or stalled):
            self.get_logger().fatal(
                "RTAB-Map exited; mapper finalized. Restart navigation before mapping again."
            )
            self.trigger_shutdown()


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    node = MappingAdapter()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_child()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
