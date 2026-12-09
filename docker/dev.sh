#!/usr/bin/env bash
# Helper for the dev container. Usage: docker/dev.sh <command>
#   build [--gpu]  build the image (--gpu: CUDA ONNX Runtime; not on the Pi)
#   up             start the container in the background
#   shell          open a shell inside the running container
#   down           stop and remove the container (volumes are kept)
#   clean          down + delete the build/install/log volumes
#   camera         Raspberry Pi CSI camera check inside the container (cam --list, libcamerasrc)
#
# On an aarch64 host (Raspberry Pi 5) compose.pi.yaml is layered on automatically: libcamera for the Pi
# camera is built into the image, the container gets the camera and UART devices. Force it with UAV_PI=1.
set -euo pipefail

cd "$(dirname "$0")"
# Account's primary group, not the current one (which is "docker" after `newgrp docker`)
export HOST_UID="$(id -u)" HOST_GID="$(id -g "$(id -un)")"
mkdir -p ../logs

if [[ "$(uname -m)" == "aarch64" || "${UAV_PI:-0}" == "1" ]]; then
    export COMPOSE_FILE=compose.yaml:compose.pi.yaml
fi

# Allow only this host user (the container runs with the same UID) to use
# the X server. Narrower than "xhost +" or "xhost +local:".
allow_x11() {
    if [[ -n "${DISPLAY:-}" ]] && command -v xhost >/dev/null; then
        xhost +SI:localuser:"$(id -un)" >/dev/null
    fi
}

case "${1:-}" in
    build)
        if [[ "${2:-}" == "--gpu" && "${COMPOSE_FILE:-}" == *compose.pi.yaml* ]]; then
            echo "--gpu: no CUDA on the Raspberry Pi" >&2; exit 2
        fi
        if [[ "${2:-}" == "--gpu" ]]; then
            export ORT_GPU=1 BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
        fi
        docker compose build dev ;;
    up)     allow_x11; docker compose up -d dev ;;
    shell)  allow_x11; docker compose exec dev bash ;;
    down)   docker compose down ;;
    clean)  docker compose down -v ;;
    camera) docker compose exec dev bash -c 'echo "== cam --list"; cam --list; echo "== libcamerasrc"; \
                gst-inspect-1.0 libcamerasrc | grep -E "^Factory Details|Version|exposure-time|analogue-gain|ae-enable"' ;;
    *)      sed -n '2,12p' "$0"; exit 1 ;;
esac
