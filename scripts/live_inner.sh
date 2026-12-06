#!/usr/bin/env bash
# Runs INSIDE the container (called by live_test.sh). Kept as a file: bringup kills any process whose
# command line contains "ros2 launch" + "bringup.launch.py", which would kill a `bash -c` wrapper.
source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash
SECS="$1"; shift
DISPLAY="${DISPLAY:-:0}" python3 ~/ros2_ws/src/scripts/live_monitor.py >/tmp/monitor.log 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
timeout -s INT "$SECS" ros2 launch uav_bringup bringup.launch.py profile:=${PROFILE:-webcam} camera:=true \
    guidance:=none headless:=true "$@" >~/ros2_ws/logs/live_stdout.txt 2>&1
exit 0
