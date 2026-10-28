"""Start target simulator, vision detector and guidance node together.

Requires PX4 SITL to be running first (~/PX4-Autopilot/run_swarm.sh).

Usage:
  ros2 launch uav_bringup bringup.launch.py
  ros2 launch uav_bringup bringup.launch.py guidance:=rl motion_mode:=sinusoidal
  ros2 launch uav_bringup bringup.launch.py headless:=true

Arguments:
  guidance     png (uav_vision_png, default) | rl (uav_rl_guidance)
               | gps_png (uav_png_intercept, uses target GPS, no vision)
  motion_mode  circle | sinusoidal | random_walk
  max_range    target motion range in metres
  headless     true: no OpenCV window, annotated frames on /camera_detect_image
  csv_path     statistics CSV for png/rl ("" = ~/ros2_ws/logs/<package>/...)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _include(pkg, launch_file, condition, args):
    path = os.path.join(get_package_share_directory(pkg), "launch", launch_file)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path),
        condition=condition,
        launch_arguments=args.items(),
    )


def generate_launch_description():
    guidance = LaunchConfiguration("guidance")
    motion_mode = LaunchConfiguration("motion_mode")
    max_range = LaunchConfiguration("max_range")
    headless = LaunchConfiguration("headless")
    csv_path = LaunchConfiguration("csv_path")

    return LaunchDescription([
        DeclareLaunchArgument("guidance", default_value="png",
                              choices=["png", "rl", "gps_png"]),
        DeclareLaunchArgument("motion_mode", default_value="circle",
                              choices=["circle", "sinusoidal", "random_walk"]),
        DeclareLaunchArgument("max_range", default_value="10.0"),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("csv_path", default_value=""),

        Node(
            package="uav_target_sim",
            executable="uav_target_sim",
            name="uav_target_sim",
            output="screen",
            parameters=[{"motion_mode": motion_mode, "max_range": max_range}],
        ),
        Node(
            package="uav_vision_dectect",
            executable="uav_vision_dectect",
            name="uav_vision_dectect",
            output="screen",
            parameters=[{"headless": headless}],
        ),

        _include("uav_vision_png", "vision_png.launch.py",
                 LaunchConfigurationEquals("guidance", "png"),
                 {"csv_path": csv_path}),
        _include("uav_rl_guidance", "rl_guidance.launch.py",
                 LaunchConfigurationEquals("guidance", "rl"),
                 {"csv_path": csv_path}),
        Node(
            package="uav_png_intercept",
            executable="uav_png_intercept",
            name="png_interceptor",
            output="screen",
            condition=LaunchConfigurationEquals("guidance", "gps_png"),
        ),
    ])
