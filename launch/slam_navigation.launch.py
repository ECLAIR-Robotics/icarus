from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from launch import LaunchDescription

ARGUMENTS = {
    "enter_mapping_mode": ("true", bool),
    "relay_goals": ("true", bool),
    "goal_topic": ("/goal_pose", str),
    "startup_timeout": ("120.0", float),
    "watchdog_period": ("5.0", float),
}


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(name, default_value=default)
            for name, (default, _type) in ARGUMENTS.items()
        ]
        + [
            Node(
                package="icarus",
                executable="slam_navigation",
                name="icarus_slam_navigation",
                output="screen",
                parameters=[
                    {
                        name: ParameterValue(
                            LaunchConfiguration(name), value_type=value_type
                        )
                        for name, (_default, value_type) in ARGUMENTS.items()
                    }
                ],
            )
        ]
    )
