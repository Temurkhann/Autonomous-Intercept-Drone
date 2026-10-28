#!/bin/bash
# =======================================================
# BC 数据采集启动脚本
# 依次启动: 仿真 → 目标机 → 检测 → PNG拦截 → 录制
#
# 用法:
#   ./launch_bc_collection.sh [mode]
#
#   mode: circle(默认) / sinusoidal / random_walk
#
# 示例:
#   ./launch_bc_collection.sh circle
#   ./launch_bc_collection.sh sinusoidal
# =======================================================
set -e

MODE="${1:-circle}"
OUT_DIR="${2:-$HOME/ros2_ws/logs/uav_bc_recorder/bc_v2_gazebo}"
MAX_DURATION="${3:-120.0}"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
WS_DIR="${WS_DIR:-$HOME/ros2_ws}"

# 非交互 shell（如 docker exec）不会加载 ~/.bashrc：按需自行加载 ROS 2 与工作空间
if ! command -v ros2 &>/dev/null; then
    source /opt/ros/humble/setup.bash
fi
if [[ ":${AMENT_PREFIX_PATH:-}:" != *":${WS_DIR}/install/uav_target_sim:"* ]] && [[ -f "${WS_DIR}/install/setup.bash" ]]; then
    source "${WS_DIR}/install/setup.bash"
fi

# 就绪检查：每秒检查一次条件，超时则退出
# 用法: wait_until <超时秒数> <描述> <命令...>
wait_until() {
    local timeout=$1 desc=$2; shift 2
    local t=0
    until "$@" >/dev/null 2>&1; do
        if (( t >= timeout )); then
            echo "  ❌ 超时 (${timeout}s): ${desc}"
            exit 1
        fi
        sleep 1
        t=$((t + 1))
    done
    echo "  ✓ ${desc} (${t}s)"
}
ros_topic_exists() { ros2 topic list | grep -qx -- "$1"; }
ros_node_exists()  { ros2 node list  | grep -qx -- "$1"; }

echo "================================================"
echo "  BC 数据采集"
echo "  模式: $MODE"
echo "  输出: $OUT_DIR"
echo "  单集最长: ${MAX_DURATION}s"
echo "================================================"

# -------------------------------------------------------
# 1. 启动 Gazebo 仿真 (PX4 + 双机 + 相机桥接)
# -------------------------------------------------------
echo ""
echo "[1/5] 启动 Gazebo 仿真..."
# run_swarm.sh 必须在 PX4-Autopilot 根目录运行（见 README）
(cd "$PX4_DIR" && ./run_swarm.sh) &
SIM_PID=$!

echo "  仿真 PID: $SIM_PID, 等待 PX4 就绪..."
# run_swarm.sh 自身会等待两架机都连上 Agent；这里等最后一个就绪信号
wait_until 300 "px4_2 已连接" ros_topic_exists /px4_2/fmu/out/vehicle_local_position
wait_until 30  "相机话题 /camera/image" ros_topic_exists /camera/image

# -------------------------------------------------------
# 2. 启动目标机仿真
# -------------------------------------------------------
echo ""
echo "[2/5] 启动目标机 (mode=$MODE)..."
ros2 run uav_target_sim uav_target_sim --ros-args -p motion_mode:="$MODE" &
TARGET_PID=$!
echo "  目标机 PID: $TARGET_PID"
wait_until 30 "节点 /uav_target_sim" ros_node_exists /uav_target_sim

# -------------------------------------------------------
# 3. 启动视觉检测
# -------------------------------------------------------
echo ""
echo "[3/5] 启动视觉检测..."
ros2 run uav_vision_dectect uav_vision_dectect &
DETECT_PID=$!
echo "  检测 PID: $DETECT_PID"
wait_until 60 "话题 /camera_detect_result" ros_topic_exists /camera_detect_result

# -------------------------------------------------------
# 4. 启动 PNG 拦截 (GPS-based, 机头对准目标)
# -------------------------------------------------------
echo ""
echo "[4/5] 启动 PNG 拦截..."
ros2 run uav_png_intercept uav_png_intercept &
PNG_PID=$!
echo "  PNG PID: $PNG_PID"
wait_until 30 "节点 /png_interceptor" ros_node_exists /png_interceptor

# -------------------------------------------------------
# 5. 启动 BC 录制器
# -------------------------------------------------------
echo ""
echo "[5/5] 启动 BC 录制器..."
ros2 run uav_bc_recorder uav_bc_recorder \
    --ros-args -p out_dir:="$OUT_DIR" -p mode:="$MODE" -p max_duration:="$MAX_DURATION" &
RECORDER_PID=$!
echo "  录制器 PID: $RECORDER_PID"

echo ""
echo "================================================"
echo "  所有节点已启动"
echo "  SIM:      $SIM_PID"
echo "  TARGET:   $TARGET_PID"
echo "  DETECT:   $DETECT_PID"
echo "  PNG:      $PNG_PID"
echo "  RECORDER: $RECORDER_PID"
echo "================================================"
echo ""
echo "按 Ctrl+C 停止所有节点"

# -------------------------------------------------------
# 退出清理
# -------------------------------------------------------
cleanup() {
    echo ""
    echo "🛑 正在关闭所有节点..."
    kill "$RECORDER_PID" "$PNG_PID" "$DETECT_PID" "$TARGET_PID" 2>/dev/null || true
    sleep 1
    kill "$SIM_PID" 2>/dev/null || true
    sleep 1
    # 清理残留
    killall -9 px4 gz-sim gz-server gz-client MicroXRCEAgent parameter_bridge 2>/dev/null || true
    echo "✅ 清理完成"
    exit 0
}

trap cleanup SIGINT SIGTERM

# 等待录制器退出
wait "$RECORDER_PID" 2>/dev/null
cleanup