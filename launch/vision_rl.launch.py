from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = {
        'speed_scale': ('0.5', float),  # of the trained 0.4 m/s, 1.0 rad/s
        'safety_stop_range': ('0.35', float),  # m from the lidar
        'time_limit_s': ('60.0', float),  # the training episode length
        'http_port': ('8081', int),
        'alarm_enabled': ('true', bool),
    }
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=value) for name, (value, _) in args.items()),
        Node(
            package='icarus',
            executable='vision_rl_node',
            name='vision_rl',
            output='screen',
            parameters=[{
                name: ParameterValue(LaunchConfiguration(name), value_type=kind)
                for name, (_, kind) in args.items()
            }],
        ),
    ])
