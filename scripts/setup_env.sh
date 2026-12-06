#!/usr/bin/env bash
# =======================================================
# Environment setup for Autonomous-Intercept-Drone
#
# Installs, skipping anything already present:
#   1. ROS 2 Humble (ros-base + dev tools)
#   2. System libraries the workspace needs (GeographicLib, Eigen, OpenCV ...)
#   3. Micro-XRCE-DDS Agent
#   4. ONNX Runtime (CPU by default, --gpu for the CUDA build) into
#      /usr/local/lib and /usr/local/include
#
# Supported OS: Ubuntu 22.04 only (ROS 2 Humble). On other releases use the
# Docker image instead, see docs/DOCKER.md.
#
# Usage:
#   scripts/setup_env.sh [--gpu]
#
#   --gpu        install the CUDA build of ONNX Runtime (needs CUDA 12 + cuDNN 9)
#
# PX4 itself runs on the flight controller; the nodes talk to it through the XRCE Agent.
# On aarch64 (Raspberry Pi 5 onboard computer): CPU ONNX Runtime for aarch64, camera tools
# (v4l-utils, GStreamer).
#
# Uses sudo when not run as root.
# =======================================================
set -euo pipefail

ROS_DISTRO=humble
XRCE_AGENT_VERSION=v2.4.3
ORT_VERSION=1.20.1

USE_GPU=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)       USE_GPU=1 ;;
        -h|--help)   sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

ARCH=$(uname -m)
if [[ ${ARCH} == aarch64 ]]; then
    [[ ${USE_GPU} -eq 1 ]] && { echo "--gpu: no CUDA ONNX Runtime for aarch64 (Raspberry Pi)" >&2; exit 2; }
fi

if [[ "$(id -u)" -eq 0 ]]; then SUDO=""; else SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive

log()  { echo -e "\n\033[1;34m==> $*\033[0m"; }
skip() { echo "    [skip] $*"; }

apt_install() {
    $SUDO apt-get install -y --no-install-recommends "$@"
}

# -------------------------------------------------------
# 0. OS check
# -------------------------------------------------------
. /etc/os-release
if [[ "${VERSION_ID}" != "22.04" ]]; then
    echo "This script supports Ubuntu 22.04 only (found ${PRETTY_NAME})." >&2
    echo "Use the Docker image instead: see docs/DOCKER.md" >&2
    exit 1
fi

# -------------------------------------------------------
# 1. ROS 2 Humble
# -------------------------------------------------------
install_ros() {
    log "ROS 2 ${ROS_DISTRO}"
    if [[ -f /opt/ros/${ROS_DISTRO}/setup.bash ]] && command -v colcon >/dev/null; then
        skip "already installed"
        return
    fi
    $SUDO apt-get update
    apt_install software-properties-common curl ca-certificates gnupg lsb-release locales
    $SUDO locale-gen en_US en_US.UTF-8
    $SUDO add-apt-repository -y universe

    if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
        local ver
        ver=$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
              | grep -F '"tag_name"' | awk -F'"' '{print $4}')
        curl -fsSL -o /tmp/ros2-apt-source.deb \
            "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ver}/ros2-apt-source_${ver}.${VERSION_CODENAME}_all.deb"
        $SUDO apt-get install -y /tmp/ros2-apt-source.deb
        rm -f /tmp/ros2-apt-source.deb
    fi
    $SUDO apt-get update
    apt_install ros-${ROS_DISTRO}-ros-base ros-dev-tools
}

# -------------------------------------------------------
# 2. Workspace system dependencies
# -------------------------------------------------------
install_workspace_deps() {
    log "Workspace dependencies"
    local pkgs=(
        build-essential cmake git wget unzip
        libeigen3-dev libgeographic-dev geographiclib-tools
        libopencv-dev python3-opencv python3-numpy python3-pip
        apache2-utils psmisc procps        # killall, pgrep
        ros-${ROS_DISTRO}-cv-bridge
        ros-${ROS_DISTRO}-ament-index-cpp
        ros-${ROS_DISTRO}-ament-index-python
        ros-${ROS_DISTRO}-launch-ros
        ros-${ROS_DISTRO}-image-transport
    )
    # uav_camera: USB (V4L2) and GStreamer sources (libcamerasrc for the Pi CSI camera comes with libcamera)
    pkgs+=(v4l-utils gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good)
    local missing=()
    for p in "${pkgs[@]}"; do
        dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
    done
    if [[ ${#missing[@]} -eq 0 ]]; then
        skip "all present"
        return
    fi
    $SUDO apt-get update
    apt_install "${missing[@]}"
}

# -------------------------------------------------------
# 3. Micro-XRCE-DDS Agent
# -------------------------------------------------------
install_xrce_agent() {
    log "Micro-XRCE-DDS Agent ${XRCE_AGENT_VERSION}"
    if command -v MicroXRCEAgent >/dev/null; then
        skip "already installed ($(command -v MicroXRCEAgent))"
        return
    fi
    local src
    src=$(mktemp -d)
    git clone --depth 1 -b "${XRCE_AGENT_VERSION}" \
        https://github.com/eProsima/Micro-XRCE-DDS-Agent.git "${src}"
    cmake -S "${src}" -B "${src}/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${src}/build" -j"$(nproc)"
    $SUDO cmake --install "${src}/build"
    $SUDO ldconfig
    rm -rf "${src}"
}

# -------------------------------------------------------
# 4. ONNX Runtime -> /usr/local/{lib,include}
# -------------------------------------------------------
install_onnxruntime() {
    local variant="cpu" pkg="onnxruntime-linux-x64-${ORT_VERSION}"
    [[ ${ARCH} == aarch64 ]] && pkg="onnxruntime-linux-aarch64-${ORT_VERSION}"
    if [[ ${USE_GPU} -eq 1 ]]; then
        variant="gpu"; pkg="onnxruntime-linux-x64-gpu-${ORT_VERSION}"
    fi
    log "ONNX Runtime ${ORT_VERSION} (${variant})"

    local marker=/usr/local/share/onnxruntime/INSTALLED
    if [[ -f ${marker} ]] && [[ "$(cat ${marker})" == "${ORT_VERSION}-${variant}" ]]; then
        skip "already installed"
        return
    fi
    if [[ ${USE_GPU} -eq 1 ]] && ! ldconfig -p | grep -q 'libcudnn.so.9'; then
        echo "    [warn] cuDNN 9 not found: the CUDA provider will fail to load and" \
             "the detector will fall back to CPU at runtime."
    fi

    local tmp
    tmp=$(mktemp -d)
    curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${pkg}.tgz" \
        | tar xz -C "${tmp}"
    # Remove a previous variant so CPU/GPU libraries never mix
    $SUDO rm -f /usr/local/lib/libonnxruntime*.so*
    $SUDO cp -r "${tmp}/${pkg}/include/." /usr/local/include/
    $SUDO cp -P "${tmp}/${pkg}"/lib/libonnxruntime*.so* /usr/local/lib/
    $SUDO mkdir -p "$(dirname ${marker})"
    echo "${ORT_VERSION}-${variant}" | $SUDO tee ${marker} >/dev/null
    $SUDO ldconfig
    rm -rf "${tmp}"
}

# TensorRT runtime for the ONNX Runtime TensorRT provider (YOLO in FP16, engine cached on disk).
# ORT 1.20 GPU is built against TensorRT 10.4; the CUDA apt repo of the nvidia/cuda base image has it.
# Without it the detector falls back to the CUDA provider.
TRT_VERSION=10.4.0.26-1+cuda12.6
install_tensorrt() {
    [[ ${USE_GPU} -eq 1 ]] || return 0
    log "TensorRT ${TRT_VERSION} (runtime libs)"
    if ldconfig -p | grep -q 'libnvinfer.so.10'; then
        skip "already installed"
        return
    fi
    if ! apt-cache madison libnvinfer10 2>/dev/null | grep -qF "${TRT_VERSION}"; then
        echo "    [warn] libnvinfer10=${TRT_VERSION} not in apt sources (needs the CUDA apt repo):" \
             "the detector will use the CUDA provider."
        return
    fi
    $SUDO apt-get install -y --no-install-recommends \
        libnvinfer10=${TRT_VERSION} libnvinfer-plugin10=${TRT_VERSION} libnvonnxparsers10=${TRT_VERSION}
    $SUDO apt-mark hold libnvinfer10 libnvinfer-plugin10 libnvonnxparsers10
}

# -------------------------------------------------------
# 5. Shell setup
# -------------------------------------------------------
setup_bashrc() {
    local line="source /opt/ros/${ROS_DISTRO}/setup.bash"
    grep -qxF "${line}" "${HOME}/.bashrc" 2>/dev/null || echo "${line}" >> "${HOME}/.bashrc"
}

install_ros
install_workspace_deps
install_xrce_agent
install_onnxruntime
install_tensorrt
setup_bashrc

log "Done"
