"""
vision_png.launch.py

启动 uav_vision_png 节点，加载 config/params.yaml 参数文件。

用法：
  ros2 launch uav_vision_png vision_png.launch.py
  ros2 launch uav_vision_png vision_png.launch.py speed_cmd:=8.0
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory('uav_vision_png')
    params_file = os.path.join(pkg_share, 'config', 'params.yaml')

    # 允许命令行覆盖关键参数
    declare_speed = DeclareLaunchArgument(
        'speed_cmd', default_value='83.3',
        description='追踪速度 (m/s)')

    declare_N = DeclareLaunchArgument(
        'N_png', default_value='4.0',
        description='比例导引系数（导航增益）')

    declare_mix = DeclareLaunchArgument(
        'pursuit_mix', default_value='0.0',
        description='速度方向向实测 LOS 混合：0 = 纯 PNG，1 = 纯追踪（静止目标）')

    declare_csv = DeclareLaunchArgument(
        'csv_path',
        default_value='',
        description='追踪统计 CSV 输出路径（空 = ~/ros2_ws/logs/uav_vision_png/vpng_pursuit_stats.csv）')

    # Camera / board profile loaded after params.yaml (uav_bringup/config/profiles/*.yaml); the default
    # loads params.yaml a second time, i.e. changes nothing
    declare_extra = DeclareLaunchArgument(
        'extra_params', default_value=params_file,
        description='参数覆盖文件（相机配置），在 params.yaml 之后加载')

    declare_launch = DeclareLaunchArgument(
        'launch_on_detect', default_value='false',
        description='true = 在地面等待检测确认后再解锁起飞')
    declare_rtl = DeclareLaunchArgument(
        'no_target_rtl_s', default_value='0.0',
        description='SEARCHING/TRACK_LOST 超过该时间 (s) 则 RTL 并停止；<=0 关闭')

    declare_no_target_action = DeclareLaunchArgument(
        'no_target_action', default_value='land',
        description="no_target_rtl_s 超时后的动作: 'land' 原地降落 | 'rtl' 返航")

    declare_log_dir = DeclareLaunchArgument(
        'log_dir',
        default_value='',
        description='任务日志目录（空 = csv_path 所在目录）')

    vision_png_node = Node(
        package='uav_vision_png',
        executable='uav_vision_png',
        name='uav_vision_png',
        output='screen',
        parameters=[
            params_file,
            LaunchConfiguration('extra_params'),
            {
                # 命令行参数可覆盖 yaml 中同名参数
                # speed_cmd:=15 would otherwise arrive as an integer and the node aborts
                'speed_cmd': ParameterValue(LaunchConfiguration('speed_cmd'), value_type=float),
                'N_png':     ParameterValue(LaunchConfiguration('N_png'), value_type=float),
                'pursuit_mix': ParameterValue(LaunchConfiguration('pursuit_mix'), value_type=float),
                'csv_path':  LaunchConfiguration('csv_path'),
                'log_dir':   LaunchConfiguration('log_dir'),
                'launch_on_detect': ParameterValue(LaunchConfiguration('launch_on_detect'), value_type=bool),
                'no_target_rtl_s': ParameterValue(LaunchConfiguration('no_target_rtl_s'), value_type=float),
                'no_target_action': ParameterValue(LaunchConfiguration('no_target_action'), value_type=str),
            }
        ],
        # 打印节点完整输出（方便调试）
        emulate_tty=True,
    )

    return LaunchDescription([
        declare_speed,
        declare_N,
        declare_mix,
        declare_csv,
        declare_log_dir,
        declare_extra,
        declare_launch,
        declare_rtl,
        declare_no_target_action,
        vision_png_node,
    ])
