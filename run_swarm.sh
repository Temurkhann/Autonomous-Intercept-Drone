#!/bin/bash

# =======================================================
# PX4 双机仿真启动脚本
# Drone 1: gz_x500_depth (带深度相机, Instance 1)
# Drone 2: gz_x500       (普通版,     Instance 2)
# 世界: grass_world
# =======================================================

set -e

# -------------------------------------------------------
# 0. 检查工作目录 & 依赖工具
# -------------------------------------------------------
if [ ! -f "build/px4_sitl_default/bin/px4" ]; then
    echo "❌ 错误：请在 PX4-Autopilot 根目录下运行此脚本"
    echo "   当前目录: $(pwd)"
    exit 1
fi

if ! command -v rotatelogs &>/dev/null; then
    echo "❌ 错误：未找到 rotatelogs，请安装 apache2-utils"
    echo "   sudo apt install apache2-utils"
    exit 1
fi

# 非交互 shell（如 docker exec）不会加载 ~/.bashrc：按需自行加载 ROS 2
if ! command -v ros2 &>/dev/null; then
    source /opt/ros/humble/setup.bash
fi

# 仿真参数：
#   NAV_DLL_ACT=0  无地面站（QGC）时不触发数传丢失保护，否则 PX4 拒绝解锁。
#                  在两架机就绪后用 px4-param 运行时设置：x500 机架文件会在
#                  PX4_PARAM_* 环境变量之后执行 param set-default NAV_DLL_ACT 2，
#                  把环境变量设置的 0（等于固件默认值）覆盖掉。
# 高度源使用 PX4 默认（气压计）。曾设置的 EKF2_HGT_REF=2（GPS 高度）会使
# px4_1 的 global position alt_valid 始终为 False，从而拒绝解锁。

# 日志轮转配置：每个日志最大 5MB，保留最近 2 个文件
LOG_MAX_SIZE="5M"
LOG_MAX_FILES=2

# 就绪检查：每秒检查一次条件，超时则退出
# 用法: wait_until <超时秒数> <描述> <命令...>
wait_until() {
    local timeout=$1 desc=$2; shift 2
    local t=0
    until "$@" >/dev/null 2>&1; do
        if (( t >= timeout )); then
            echo "❌ 超时 (${timeout}s): ${desc}"
            cleanup 1
        fi
        sleep 1
        t=$((t + 1))
    done
    echo "   -> ✓ ${desc} (${t}s)"
}

# 退出时清理所有子进程（Ctrl+C、kill 或就绪检查超时）
# 用法: cleanup [退出码]
cleanup() {
    local rc=${1:-0}
    echo ""
    echo "🛑 正在关闭所有进程..."
    kill ${PID1:-} ${PID2:-} ${PID_AGENT:-} ${PID_BRIDGE:-} 2>/dev/null || true
    sleep 1
    killall -9 px4 gz-sim gz-server gz-client MicroXRCEAgent parameter_bridge 2>/dev/null || true
    pkill -9 -f "gz sim" 2>/dev/null || true   # Gazebo 服务端进程名为 "gz sim ..."，killall 匹配不到
    echo "✅ 清理完成"
    exit "${rc}"
}
trap cleanup SIGINT SIGTERM

no_stale_processes() {
    ! pgrep -x px4 && ! pgrep -x MicroXRCEAgent && ! pgrep -f parameter_bridge && ! pgrep -f "gz sim"
}
gz_topic_exists()  { gz topic -l | grep -q -- "$1"; }
ros_topic_exists() { ros2 topic list | grep -qx -- "$1"; }

# -------------------------------------------------------
# 1. 彻底清理残留进程
# -------------------------------------------------------
echo "🧹 正在清理残留进程..."
killall -9 px4 gz-sim gz-server gz-client MicroXRCEAgent parameter_bridge 2>/dev/null || true
pkill -9 -f "gz sim" 2>/dev/null || true   # Gazebo 服务端进程名为 "gz sim ..."，killall 匹配不到
wait_until 10 "残留进程已退出" no_stale_processes

# 清理旧日志
if ls *.log 1>/dev/null 2>&1; then
    rm -f ./*.log
    echo "   -> 已清除旧的运行日志 (*.log)"
fi

# 清理 PX4 仿真缓存
PX4_LOG_DIR="build/px4_sitl_default/tmp/rootfs/log"
if [ -d "$PX4_LOG_DIR" ]; then
    rm -rf "${PX4_LOG_DIR:?}"/*
    echo "   -> 已清理 PX4 仿真缓存日志"
fi

# -------------------------------------------------------
# 2. 启动 MicroXRCEAgent (ROS 2 通信桥)
# -------------------------------------------------------
echo ""
echo "📡 正在启动 MicroXRCEAgent..."
MicroXRCEAgent udp4 -p 8888 2>&1 | rotatelogs -n $LOG_MAX_FILES agent.log $LOG_MAX_SIZE &
PID_AGENT=$!
echo "   -> Agent PID: $PID_AGENT (日志: agent.log, 最大 ${LOG_MAX_SIZE} x${LOG_MAX_FILES})"
wait_until 10 "MicroXRCEAgent 已运行" pgrep -x MicroXRCEAgent

# -------------------------------------------------------
# 3. 启动第一架无人机 (带深度相机, Instance 1)
#    同时拉起 Gazebo 仿真服务器 + grass_world
# -------------------------------------------------------
echo ""
echo "🚀 正在启动 Drone 1 (gz_x500_depth, Instance 1)..."
PX4_GZ_WORLD=grass_world \
PX4_SYS_AUTOSTART=4002 \
PX4_GZ_MODEL_POSE="0,0" \
PX4_SIM_MODEL=gz_x500_depth \
    ./build/px4_sitl_default/bin/px4 -i 1 2>&1 | rotatelogs -n $LOG_MAX_FILES drone1.log $LOG_MAX_SIZE &
PID1=$!
echo "   -> Drone 1 PID: $PID1 (日志: drone1.log, 最大 ${LOG_MAX_SIZE} x${LOG_MAX_FILES})"

echo ""
echo "⏳ 等待 Gazebo 世界加载与相机话题..."
GZ_CAMERA_TOPIC="/world/grass_world/model/x500_depth_1/link/camera_link/sensor/IMX214/image"
wait_until 120 "Gazebo 相机话题 ${GZ_CAMERA_TOPIC}" gz_topic_exists "${GZ_CAMERA_TOPIC}"

	# -------------------------------------------------------
	# 4. 启动 ROS 2 相机桥接 (YAML 内嵌，直接映射到 /camera/image)
	# -------------------------------------------------------
	echo ""
	echo "🌉 正在启动 ROS 2 相机桥接..."

	cat > /tmp/camera_bridge.yaml << YEOF
- ros_topic_name: "/camera/image"
  gz_topic_name: "${GZ_CAMERA_TOPIC}"
  ros_type_name: "sensor_msgs/msg/Image"
  gz_type_name: "gz.msgs.Image"
  direction: GZ_TO_ROS
YEOF

	ros2 run ros_gz_bridge parameter_bridge \
	    --ros-args -p config_file:="/tmp/camera_bridge.yaml" \
	    2>&1 | rotatelogs -n $LOG_MAX_FILES bridge.log $LOG_MAX_SIZE &
	PID_BRIDGE=$!
	echo "   -> Bridge PID: $PID_BRIDGE (bridge.log)"
	wait_until 30 "ROS 话题 /camera/image" ros_topic_exists /camera/image
echo ""
echo "🚀 正在启动 Drone 2 (gz_x500, Instance 2)..."
PX4_GZ_STANDALONE=1 \
PX4_GZ_WORLD=grass_world \
PX4_SYS_AUTOSTART=4001 \
PX4_GZ_MODEL_POSE="20,0" \
PX4_SIM_MODEL=gz_x500 \
    ./build/px4_sitl_default/bin/px4 -i 2 2>&1 | rotatelogs -n $LOG_MAX_FILES drone2.log $LOG_MAX_SIZE &
PID2=$!
echo "   -> Drone 2 PID: $PID2 (日志: drone2.log, 最大 ${LOG_MAX_SIZE} x${LOG_MAX_FILES})"
wait_until 60 "px4_1 已连接 XRCE Agent" ros_topic_exists /px4_1/fmu/out/vehicle_local_position
wait_until 60 "px4_2 已连接 XRCE Agent" ros_topic_exists /px4_2/fmu/out/vehicle_local_position

# 无地面站仿真：关闭数传丢失保护（见脚本开头说明）
for inst in 1 2; do
    ./build/px4_sitl_default/bin/px4-param --instance "$inst" set NAV_DLL_ACT 0 >/dev/null
done
echo "   -> ✓ NAV_DLL_ACT=0 (px4_1, px4_2)"

# -------------------------------------------------------
# 6. 启动摘要
# -------------------------------------------------------
echo ""
echo "✅ 所有系统启动完成！"
echo "================================================"
echo "  MicroXRCEAgent : PID $PID_AGENT  (port 8888)"
echo "  Drone 1 (相机)  : PID $PID1      Instance 1  UXRCE_DDS_KEY=2  /px4_1/"
echo "  Drone 2 (普通)  : PID $PID2      Instance 2  UXRCE_DDS_KEY=3  /px4_2/"
echo "  Camera Bridge  : PID $PID_BRIDGE"
echo "------------------------------------------------"
echo "  日志限制        : 每个最大 ${LOG_MAX_SIZE}，保留 ${LOG_MAX_FILES} 个文件"
echo "  相机话题        : /camera/image"
echo "  世界地图        : grass_world"
echo "  Drone 1 位置   : (0,  0)"
echo "  Drone 2 位置   : (0, 20)"
echo "================================================"
echo ""
echo "  验证命令:"
echo "  ros2 topic list | grep camera"
echo "  ros2 topic hz /camera/image"
echo "  ros2 topic list | grep px4"
echo ""
echo "按 Ctrl+C 关闭所有仿真进程"

# -------------------------------------------------------
# 7. 等待主进程退出（cleanup 见脚本开头）
# -------------------------------------------------------
wait "$PID1" "$PID2" "$PID_AGENT" "$PID_BRIDGE"
