from launch.actions import DeclareLaunchArgument
from launch.substitutions import (
    EnvironmentVariable,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    home = EnvironmentVariable("HOME")
    weights = PathJoinSubstitution(
        [home, ".cache", "icarus", "person_approach", "yolo11n-pose.pt"]
    )
    python_executable = PathJoinSubstitution(
        [home, ".cache", "icarus", "person_approach", "venv", "bin", "python"]
    )
    arguments = {
        "weights": (weights, str),
        "device": ("cuda", str),
        "enable_motion": ("false", bool),
        "continuous_motion": ("false", bool),
        "box_threshold": ("0.35", float),
        "keypoint_threshold": ("0.45", float),
    }
    parameters = {
        name: ParameterValue(LaunchConfiguration(name), value_type=kind)
        for name, (_, kind) in arguments.items()
    }
    return LaunchDescription(
        [
            DeclareLaunchArgument("python_executable", default_value=python_executable),
            *(
                DeclareLaunchArgument(name, default_value=default)
                for name, (default, _) in arguments.items()
            ),
            Node(
                package="icarus",
                executable="icarus_node",
                name="icarus_node",
                output="screen",
                prefix=[LaunchConfiguration("python_executable")],
                parameters=[{"person_approach": True}, parameters],
            ),
        ]
    )
