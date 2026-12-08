from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = {
        'image_topic': '/mars/main_camera/left/image_rect',  # mono8, rectified
        'depth_topic': '/mars/main_camera/depth/image_rect_raw',
        'camera_info_topic': '/mars/main_camera/left/camera_info',
        'rate_hz': '3.0',
        'model_id': 'google/owlvit-base-patch32',
        'score_threshold': '0.4',
        'min_aspect': '1.5',  # box width/height to count as lying (side-on)
        'max_top_height': '0.6',  # or, for narrower boxes within depth range, box top this low (m)
        'approach': 'false',  # true: send rl_nav goals toward the person (run rl_nav.launch.py too)
        'standoff': '0.5',
        'head_angle_deg': '15',  # the training sim's head pitch (+ = up, 0 = level); held at 1 Hz
        'hold_head': 'true',
    }
    return LaunchDescription([
        *(DeclareLaunchArgument(name, default_value=value) for name, value in args.items()),
        Node(
            package='icarus',
            executable='distress_node',
            name='distress',
            output='screen',
            parameters=[{name: LaunchConfiguration(name) for name in args}],
        ),
    ])
