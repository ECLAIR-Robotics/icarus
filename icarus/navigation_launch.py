"""Reuse pinned Innate navigation, replacing only its mapping launch action."""

import importlib.util
import time
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

from launch import LaunchContext, LaunchDescription


def ensure_navigation_stopped() -> None:
    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    probe = rclpy.create_node(
        "icarus_navigation_preflight", context=context, use_global_arguments=False
    )
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(probe)
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        existing = {
            name
            for name, namespace in probe.get_node_names_and_namespaces()
            if namespace == "/"
        }
        if existing & {"mode_manager", "slam_toolbox", "rtabmap"}:
            raise RuntimeError(
                "Stop the existing navigation launch before starting ICARUS navigation"
            )
    finally:
        probe.destroy_node()
        executor.shutdown()
        context.try_shutdown()


def navigation_actions(context: LaunchContext) -> list:
    ensure_navigation_stopped()
    share = Path(get_package_share_directory("mars_nav"))
    source = share / "launch/mode_manager.launch.py"
    spec = importlib.util.spec_from_file_location("icarus_innate_navigation", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    for action in description.entities:
        if isinstance(action, IncludeLaunchDescription):
            action.launch_description_source.get_launch_description(context)
    matches = [
        action
        for action in description.entities
        if isinstance(action, IncludeLaunchDescription)
        and str(action.launch_description_source.location).endswith(
            "/mapping.launch.py"
        )
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "Innate navigation launch layout changed; refusing to start duplicate mappers"
        )
    params = {
        key: LaunchConfiguration(key).perform(context)
        for key in (
            "rgb_topic",
            "depth_topic",
            "camera_info_topic",
            "scan_topic",
            "odom_topic",
            "database_root",
        )
    }
    params.update(
        use_sim_time=LaunchConfiguration("use_sim_time").perform(context).lower()
        == "true",
        config_file=str(
            Path(get_package_share_directory("icarus")) / "config/rtabmap.yaml"
        ),
    )
    replacement = Node(
        package="icarus",
        executable="mapping_adapter",
        name="slam_toolbox",
        parameters=[params],
        output="screen",
    )
    return [
        replacement if action is matches[0] else action
        for action in description.entities
    ]


def generate_launch_description() -> LaunchDescription:
    defaults = {
        "use_sim_time": "false",
        "rgb_topic": "/mars/main_camera/left/image_rect_color",
        "depth_topic": "/mars/main_camera/depth/image_rect_raw",
        "camera_info_topic": "/mars/main_camera/left/camera_info",
        "scan_topic": "/scan",
        "odom_topic": "/odom",
        "database_root": str(Path.home() / "icarus-maps"),
    }
    return LaunchDescription(
        [
            DeclareLaunchArgument(name, default_value=value)
            for name, value in defaults.items()
        ]
        + [OpaqueFunction(function=navigation_actions)]
    )
