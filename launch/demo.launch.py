"""Unified ROS 2 launch file for the Icarus multi-demo stack.

Brings up:
  - icarus_slam_navigation (optional, enable_slam:=true)
  - icarus_vlm_slam_planner (top-down /map -> Claude Vision VLM -> /goal_pose)
  - icarus_distress_node (optional, enable_distress:=true — OWL-ViT + RL nav goal handoff)
  - icarus_demo_orchestrator (browser Demo Hub UI on port 8090)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("port", default_value="8090", description="Demo Hub HTTP port"),
        DeclareLaunchArgument("enable_slam", default_value="true", description="Launch slam_navigation supervisor"),
        DeclareLaunchArgument("enable_distress", default_value="false", description="Launch OWL-ViT distress_node"),
        DeclareLaunchArgument("enable_vision_rl", default_value="false", description="Launch GRU vision_rl_node (port 8081)"),
        DeclareLaunchArgument("vision_rl_url", default_value="http://localhost:8081", description="vision_rl_node HTTP URL"),
        DeclareLaunchArgument("distress_approach", default_value="true", description="Allow distress_node to drive via RL nav"),
        DeclareLaunchArgument("cartpole_url", default_value="", description="Optional live mjwarp/web_ui.py URL"),
        Node(
            package="icarus",
            executable="slam_navigation",
            name="icarus_slam_navigation",
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_slam")),
        ),
        Node(
            package="icarus",
            executable="vlm_slam_planner",
            name="icarus_vlm_slam_planner",
            output="screen",
        ),
        Node(
            package="icarus",
            executable="distress_node",
            name="icarus_distress_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_distress")),
            parameters=[{"approach": LaunchConfiguration("distress_approach")}],
        ),
        Node(
            package="icarus",
            executable="vision_rl_node",
            name="vision_rl",
            output="screen",
            condition=IfCondition(LaunchConfiguration("enable_vision_rl")),
            parameters=[{"http_port": 8081}],
        ),
        Node(
            package="icarus",
            executable="demo_orchestrator",
            name="icarus_demo_orchestrator",
            output="screen",
            arguments=[
                "--ros",
                "--port", LaunchConfiguration("port"),
                "--cartpole-url", LaunchConfiguration("cartpole_url"),
                "--vision-rl-url", LaunchConfiguration("vision_rl_url"),
            ],
        ),
    ])
