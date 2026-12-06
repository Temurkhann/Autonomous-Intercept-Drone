"""Start camera, vision detector and guidance node together.

Requires PX4 (px4_1 = pursuer) and MicroXRCEAgent to be running first, and a /camera/image
publisher unless camera:=true.

Usage:
  ros2 launch uav_bringup bringup.launch.py
  ros2 launch uav_bringup bringup.launch.py guidance:=rl
  ros2 launch uav_bringup bringup.launch.py headless:=true
  ros2 launch uav_bringup bringup.launch.py profile:=webcam camera:=true guidance:=none   # USB webcam test
  ros2 launch uav_bringup bringup.launch.py profile:=pi5_cam3 camera:=true \
      headless:=true speed_cmd:=5.0          # Raspberry Pi 5 onboard

Arguments:
  guidance     png (uav_vision_png, default) | rl (uav_rl_guidance)
               | gps_png (uav_png_pursuit, uses target GPS, no vision)
               | none (camera + detector only, no PX4 needed: bench / webcam test)
  headless     true: no OpenCV window, annotated frames on /camera_detect_image
  profile      camera / board profile: uav_bringup/config/profiles/<profile>.yaml, loaded after every
               node's params.yaml (focal length, image size, pixel gains, CPU-only). Make one with
               scripts/make_camera_profile.py. default = the camera params.yaml is tuned for
  camera       true: start uav_camera (onboard camera -> /camera/image, settings from the profile)
  launch_on_detect  true (png / rl guidance): wait on the ground, arm and take off only once the detector
               confirmed a target. false: take off right after guidance_delay
  no_target_rtl_s  png / rl guidance: LAND / RTL (no_target_action) and stop after this long without a target (s); 0 = never
  no_target_action  png / rl guidance: land (in place, default) | rtl (return to launch)
  detector_backend  aerial (aerial_s_v1 YOLO26s, 4 classes) | yolo (old poligon_ft_v2);
               default = detector_backend in uav_vision_dectect/config/params.yaml
  det_init_thresh / det_max_box_frac  detector overrides for A/B runs (default = detector params.yaml)
  csv_path     statistics CSV for png/rl ("" = <run dir>/... for png, ~/ros2_ws/logs/<package>/ for rl)
  pursuit_mix  0.0 (default) = PNG ... 1.0 = pure pursuit. Use 1.0 for a stationary or slowly
               wandering target: PNG leaves the accumulated lateral error on it, 1.5-2.3 m misses
  speed_cmd    pursuit speed for png guidance in m/s (default 83.3 = 300 km/h). A stationary target
               is hit at 15: at 70 the pursuer passes 0.84 m to the side, there is no time left to
               correct the lateral error
  telegram     true (default): send the run status to Telegram as ONE message that is edited as the run
               goes on (scripts/telegram_status.py). Needs TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID (env or
               ~/.config/uav_telegram.env); without them it does nothing
  guidance_delay  seconds to wait before starting the pursuer guidance node (default 0)

Set PURSUIT_LOG_ROOT to change the parent of the per-run log folders
(default ~/ros2_ws/logs/runs).

Every launch writes its logs to <log_root>/<YYYYmmdd_HHMMSS>/ (also linked as
<log_root>/latest):
  mission_events.log      guidance state changes, lock, pursuit progress, contact, summary
  mission_telemetry.csv   10 Hz position, speed, commands, distance flown / to target
  vpng_pursuit_stats.csv  per-tick pursuit statistics (png guidance)
  detector_events.log     YOLO detection, lock confirmation, lock loss
  detector_frames.csv     every camera frame: lock status, score, bbox, inference time
  ros/                    raw ROS 2 logs of every node
"""
import os
import signal
import time
from datetime import datetime

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _include(pkg, launch_file, condition, args):
    path = os.path.join(get_package_share_directory(pkg), "launch", launch_file)
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(path),
        condition=condition,
        launch_arguments=args.items(),
    )


# Executables this launch starts. A stack left over from an earlier launch keeps
# publishing to /px4_1/fmu/in/trajectory_setpoint and /camera_detect_result: in run
# 20261031_122614 nine stacks ran at once, PX4 got interleaved velocity setpoints
# (5.7 -> -5.1 m/s within 0.4 s) and tilted to the 55 deg limit.
_STACK_EXECUTABLES = ("uav_camera", "uav_vision_dectect", "uav_vision_png",
                      "uav_rl_guidance", "uav_png_pursuit")


def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def _stop_previous_stacks():
    """Stop earlier bringup launches and their nodes before starting a new stack."""
    own = {os.getpid(), os.getppid()}
    victims = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in own:
            continue
        cmd = _cmdline(entry)
        if ("bringup.launch.py" in cmd and "ros2 launch" in cmd) or any(
                f"/lib/{exe}/{exe}" in cmd for exe in _STACK_EXECUTABLES) \
                or "/lib/uav_bringup/telegram_status.py" in cmd:   # orphan would keep editing the old run's message
            victims.append(int(entry))
    if not victims:
        return 0
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in victims:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        deadline = time.time() + 3.0
        while time.time() < deadline and any(os.path.exists(f"/proc/{p}") for p in victims):
            time.sleep(0.1)
    return len(victims)


def _make_run_dir(log_root):
    run_dir = os.path.join(log_root, datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(run_dir, "ros"), exist_ok=True)
    latest = os.path.join(log_root, "latest")
    try:
        if os.path.islink(latest):
            os.remove(latest)
        os.symlink(os.path.basename(run_dir), latest)
    except OSError:
        pass
    return run_dir


def _yaml_float(params_path, key, default):
    """A float of the detector params file (launch default), `default` when missing."""
    try:
        import yaml
        with open(params_path) as f:
            p = yaml.safe_load(f)["uav_vision_dectect"]["ros__parameters"]
        return str(float(p.get(key, default)))
    except (OSError, KeyError, TypeError, ValueError, ImportError):
        return str(default)


def _yaml_backend(params_path):
    """detector_backend of the detector params file (launch default), 'aerial' when missing."""
    try:
        import yaml
        with open(params_path) as f:
            p = yaml.safe_load(f)["uav_vision_dectect"]["ros__parameters"]
        return str(p.get("detector_backend", "aerial"))
    except (OSError, KeyError, TypeError, ImportError):
        return "aerial"


def generate_launch_description():
    stopped = _stop_previous_stacks()
    detector_params = os.path.join(get_package_share_directory("uav_vision_dectect"), "config", "params.yaml")
    log_root = os.environ.get(
        "PURSUIT_LOG_ROOT", os.path.expanduser("~/ros2_ws/logs/runs"))
    run_dir = _make_run_dir(log_root)

    guidance = LaunchConfiguration("guidance")
    headless = LaunchConfiguration("headless")
    csv_path = LaunchConfiguration("csv_path")
    profile_file = PathJoinSubstitution([get_package_share_directory("uav_bringup"), "config", "profiles",
                                         [LaunchConfiguration("profile"), ".yaml"]])
    camera_params = os.path.join(get_package_share_directory("uav_camera"), "config", "params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("guidance", default_value="png",
                              choices=["png", "rl", "gps_png", "none"]),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("profile", default_value="default"),
        DeclareLaunchArgument("camera", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("launch_on_detect", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("no_target_rtl_s", default_value="0.0"),
        DeclareLaunchArgument("no_target_action", default_value="land", choices=["land", "rtl"]),
        # aerial (aerial_s_v1, 4 classes) | yolo (old poligon_ft_v2); default = params.yaml detector_backend
        DeclareLaunchArgument("detector_backend", default_value=_yaml_backend(detector_params),
                              choices=["aerial", "yolo"]),
        # detector tuning overrides for A/B runs; default = value in the detector params.yaml
        DeclareLaunchArgument("det_init_thresh", default_value=_yaml_float(detector_params, "det_init_thresh", 0.6)),
        DeclareLaunchArgument("det_max_box_frac", default_value=_yaml_float(detector_params, "det_max_box_frac", 0.0)),
        # video file test source for uav_camera (camera:=true), e.g. camera_source:=/home/dev/Videos/DroneTest1.mp4;
        # default "" = the profile's source
        DeclareLaunchArgument("camera_source", default_value=""),
        DeclareLaunchArgument("camera_loop", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("csv_path", default_value=""),
        DeclareLaunchArgument("telegram", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("guidance_delay", default_value="0.0"),
        DeclareLaunchArgument("speed_cmd", default_value="83.3"),
        # 1.0 (pure pursuit) for a stationary or slowly wandering target, 0.0 (PNG) otherwise.
        # PNG leaves the accumulated lateral error on a stationary target: 1.5-2.3 m misses (run 20261101_080841)
        DeclareLaunchArgument("pursuit_mix", default_value="0.0"),
        SetEnvironmentVariable("ROS_LOG_DIR", os.path.join(run_dir, "ros")),
        # Large shared-memory segment for the 6 MB camera frames: with the Fast DDS default only
        # ~50% of the frames reached the detector (see config/fastdds_camera.xml)
        SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", os.environ.get(
            "FASTRTPS_DEFAULT_PROFILES_FILE",
            os.path.join(get_package_share_directory("uav_bringup"), "config", "fastdds_camera.xml"))),
        LogInfo(msg="Run logs: " + run_dir),
        LogInfo(msg=f"Stopped {stopped} process(es) of a previous bringup stack"
                if stopped else "No previous bringup stack running"),

        Node(   # run status -> Telegram (separate process: a dead network never touches the nodes)
            package="uav_bringup",
            executable="telegram_status.py",
            name="telegram_status",
            output="screen",
            arguments=["--run-dir", run_dir, "--guidance", guidance],
            condition=IfCondition(LaunchConfiguration("telegram")),
        ),
        Node(
            package="uav_camera",
            executable="uav_camera",
            name="uav_camera",
            output="screen",
            parameters=[camera_params, profile_file],
            condition=IfCondition(PythonExpression(
                ["'", LaunchConfiguration("camera"), "' == 'true' and '", LaunchConfiguration("camera_source"), "' == ''"])),
        ),
        Node(   # video file as the camera (camera_source:=<file>.mp4)
            package="uav_camera",
            executable="uav_camera",
            name="uav_camera",
            output="screen",
            parameters=[camera_params, profile_file,
                        {"source": LaunchConfiguration("camera_source"),
                         "loop": ParameterValue(LaunchConfiguration("camera_loop"), value_type=bool)}],
            condition=IfCondition(PythonExpression(
                ["'", LaunchConfiguration("camera"), "' == 'true' and '", LaunchConfiguration("camera_source"), "' != ''"])),
        ),
        Node(
            package="uav_vision_dectect",
            executable="uav_vision_dectect",
            name="uav_vision_dectect",
            output="screen",
            parameters=[detector_params, profile_file,
                        {"headless": headless, "log_dir": run_dir,
                         "detector_backend": LaunchConfiguration("detector_backend"),
                         "det_init_thresh": ParameterValue(LaunchConfiguration("det_init_thresh"), value_type=float),
                         "det_max_box_frac": ParameterValue(LaunchConfiguration("det_max_box_frac"), value_type=float)}],
        ),

        TimerAction(period=LaunchConfiguration("guidance_delay"), actions=[
            _include("uav_vision_png", "vision_png.launch.py",
                     LaunchConfigurationEquals("guidance", "png"),
                     {"csv_path": csv_path, "log_dir": run_dir, "extra_params": profile_file,
                      "launch_on_detect": LaunchConfiguration("launch_on_detect"),
                      "no_target_rtl_s": LaunchConfiguration("no_target_rtl_s"),
                      "no_target_action": LaunchConfiguration("no_target_action"),
                      "speed_cmd": LaunchConfiguration("speed_cmd"),
                      "pursuit_mix": LaunchConfiguration("pursuit_mix")}),
            _include("uav_rl_guidance", "rl_guidance.launch.py",
                     LaunchConfigurationEquals("guidance", "rl"),
                     {"csv_path": csv_path, "extra_params": profile_file,
                      "launch_on_detect": LaunchConfiguration("launch_on_detect"),
                      "no_target_rtl_s": LaunchConfiguration("no_target_rtl_s"),
                      "no_target_action": LaunchConfiguration("no_target_action")}),
            Node(
                package="uav_png_pursuit",
                executable="uav_png_pursuit",
                name="png_pursuer",
                output="screen",
                condition=LaunchConfigurationEquals("guidance", "gps_png"),
            ),
        ]),
    ])
