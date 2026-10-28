#!/usr/bin/env bash
# =======================================================
# Environment setup for Autonomous-Intercept-Drone (simulation only)
#
# Installs, skipping anything already present:
#   1. ROS 2 Humble (ros-base + dev tools)
#   2. Gazebo Harmonic + ros_gz for Humble (ros-humble-ros-gzharmonic,
#      the non-default Humble/Harmonic pairing from packages.osrfoundation.org)
#   3. System libraries the workspace needs (GeographicLib, Eigen, OpenCV ...)
#   4. Micro-XRCE-DDS Agent
#   5. ONNX Runtime (CPU by default, --gpu for the CUDA build) into
#      /usr/local/lib and /usr/local/include
#   6. PX4-Autopilot (cloned to --px4-dir, Tools/setup/ubuntu.sh, SITL build)
#
# Supported OS: Ubuntu 22.04 only (ROS 2 Humble). On other releases use the
# Docker image instead, see docs/DOCKER.md.
#
# Usage:
#   scripts/setup_env.sh [--gpu] [--no-px4 | --px4-only] [--px4-dir DIR]
#
#   --gpu        install the CUDA build of ONNX Runtime (needs CUDA 12 + cuDNN 9)
#   --no-px4     install everything except PX4-Autopilot
#   --px4-only   only clone/set up/build PX4-Autopilot
#   --px4-dir    PX4 checkout location (default: ~/PX4-Autopilot)
#
# Uses sudo when not run as root.
# =======================================================
set -euo pipefail

ROS_DISTRO=humble
PX4_VERSION=v1.16.2        # must stay on v1.16.x to match the px4_msgs submodule
XRCE_AGENT_VERSION=v2.4.3
ORT_VERSION=1.20.1

USE_GPU=0
DO_SYSTEM=1
DO_PX4=1
PX4_DIR="${HOME}/PX4-Autopilot"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)       USE_GPU=1 ;;
        --no-px4)    DO_PX4=0 ;;
        --px4-only)  DO_SYSTEM=0 ;;
        --px4-dir)   PX4_DIR="$2"; shift ;;
        -h|--help)   sed -n '2,27p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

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
# 2. Gazebo Harmonic + ros_gz (Humble/Harmonic pairing)
# -------------------------------------------------------
install_gazebo() {
    log "Gazebo Harmonic + ros-${ROS_DISTRO}-ros-gzharmonic"
    if dpkg -s gz-harmonic >/dev/null 2>&1 && dpkg -s ros-${ROS_DISTRO}-ros-gzharmonic >/dev/null 2>&1; then
        skip "already installed"
        return
    fi
    if [[ ! -f /etc/apt/sources.list.d/gazebo-stable.list ]]; then
        $SUDO curl -fsSL https://packages.osrfoundation.org/gazebo.gpg \
            -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
        echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable ${VERSION_CODENAME} main" \
            | $SUDO tee /etc/apt/sources.list.d/gazebo-stable.list >/dev/null
    fi
    $SUDO apt-get update
    # ros-humble-ros-gzharmonic comes from the OSRF repo, not packages.ros.org
    apt_install gz-harmonic ros-${ROS_DISTRO}-ros-gzharmonic
}

# -------------------------------------------------------
# 3. Workspace system dependencies
# -------------------------------------------------------
install_workspace_deps() {
    log "Workspace dependencies"
    local pkgs=(
        build-essential cmake git wget unzip
        libeigen3-dev libgeographic-dev geographiclib-tools
        libopencv-dev python3-opencv python3-numpy python3-pip
        apache2-utils                      # rotatelogs, used by run_swarm.sh
        ros-${ROS_DISTRO}-cv-bridge
        ros-${ROS_DISTRO}-ament-index-cpp
        ros-${ROS_DISTRO}-ament-index-python
        ros-${ROS_DISTRO}-launch-ros
        ros-${ROS_DISTRO}-image-transport
    )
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
# 4. Micro-XRCE-DDS Agent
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
# 5. ONNX Runtime -> /usr/local/{lib,include}
# -------------------------------------------------------
install_onnxruntime() {
    local variant="cpu" pkg="onnxruntime-linux-x64-${ORT_VERSION}"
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

# -------------------------------------------------------
# 6. PX4-Autopilot
# -------------------------------------------------------
install_px4() {
    log "PX4-Autopilot ${PX4_VERSION} in ${PX4_DIR}"
    if [[ ! -d "${PX4_DIR}/.git" ]]; then
        git clone --recursive --depth 1 --shallow-submodules -b "${PX4_VERSION}" \
            https://github.com/PX4/PX4-Autopilot.git "${PX4_DIR}"
    else
        local cur
        cur=$(git -C "${PX4_DIR}" describe --tags --exact-match 2>/dev/null || echo unknown)
        if [[ "${cur}" != "${PX4_VERSION}" ]]; then
            echo "    [warn] ${PX4_DIR} is at '${cur}', expected ${PX4_VERSION}." \
                 "Leaving it untouched; px4_msgs may not match." >&2
        else
            skip "clone exists at ${PX4_VERSION}"
        fi
    fi

    local stamp="${PX4_DIR}/.setup_env_ubuntu_done"
    if [[ -f "${stamp}" ]]; then
        skip "Tools/setup/ubuntu.sh already ran"
    else
        # --no-nuttx: simulation only, no hardware toolchain
        bash "${PX4_DIR}/Tools/setup/ubuntu.sh" --no-nuttx
        touch "${stamp}"
    fi

    if [[ -x "${PX4_DIR}/build/px4_sitl_default/bin/px4" ]]; then
        skip "SITL already built"
    else
        make -C "${PX4_DIR}" px4_sitl
    fi
}

# -------------------------------------------------------
# 7. Shell setup
# -------------------------------------------------------
setup_bashrc() {
    local line="source /opt/ros/${ROS_DISTRO}/setup.bash"
    grep -qxF "${line}" "${HOME}/.bashrc" 2>/dev/null || echo "${line}" >> "${HOME}/.bashrc"
}

if [[ ${DO_SYSTEM} -eq 1 ]]; then
    install_ros
    install_gazebo
    install_workspace_deps
    install_xrce_agent
    install_onnxruntime
fi
if [[ ${DO_PX4} -eq 1 ]]; then
    install_px4
fi
setup_bashrc

log "Done"
