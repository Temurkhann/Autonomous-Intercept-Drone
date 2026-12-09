# Ubuntu 22.04 + ROS 2 Humble + Micro-XRCE-DDS Agent + ONNX Runtime
#
# CPU ONNX Runtime (default):
#   docker compose -f docker/compose.yaml build
# CUDA ONNX Runtime (YOLO on the GPU):
#   ORT_GPU=1 BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 \
#     docker compose -f docker/compose.yaml build
#
# Raspberry Pi 5 (Raspberry Pi OS host) with a CSI camera: Ubuntu's libcamera does not know the Pi 5 ISP,
# so build the Raspberry Pi fork (libpisp + libcamera + the GStreamer libcamerasrc plugin) into /usr/local:
#   LIBCAMERA_RPI=1 docker compose -f docker/compose.yaml build      (docker/dev.sh build does this on aarch64)
#
# The repo is not copied in: it is bind-mounted at ~/ros2_ws/src at runtime.
ARG BASE_IMAGE=ubuntu:22.04
ARG LIBCAMERA_RPI=0

# --- Raspberry Pi libcamera fork (only built when LIBCAMERA_RPI=1; BuildKit skips the unused stage) ---------------
FROM ${BASE_IMAGE} AS libcamera-build-1
ARG LIBPISP_TAG=v1.8.0
ARG LIBCAMERA_TAG=v0.8.0+rpt20261104
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential pkg-config ninja-build python3 python3-pip python3-yaml python3-ply \
        python3-jinja2 openssl libssl-dev libyaml-dev libgnutls28-dev libudev-dev libevent-dev libdrm-dev \
        libjpeg-dev libtiff-dev libglib2.0-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
        nlohmann-json3-dev libboost-dev \
 && rm -rf /var/lib/apt/lists/* \
 && pip3 install --no-cache-dir 'meson>=1.0.1'
# DESTDIR copy (/opt/rpi-install/usr/local) goes to the final image; the plain install lets libcamera find libpisp while it builds
RUN git clone --depth 1 --branch "${LIBPISP_TAG}" https://github.com/raspberrypi/libpisp.git /src/libpisp \
 && meson setup /src/libpisp/build /src/libpisp --prefix=/usr/local --libdir=lib --buildtype=release \
        -Dlogging=disabled -Dexamples=false \
 && ninja -C /src/libpisp/build \
 && meson install -C /src/libpisp/build \
 && DESTDIR=/opt/rpi-install meson install -C /src/libpisp/build
RUN git clone --depth 1 --branch "${LIBCAMERA_TAG}" https://github.com/raspberrypi/libcamera.git /src/libcamera \
 && meson setup /src/libcamera/build /src/libcamera --prefix=/usr/local --libdir=lib --buildtype=release \
        -Dpipelines=rpi/pisp,rpi/vc4 -Dipas=rpi/pisp,rpi/vc4 -Dgstreamer=enabled -Dcam=enabled \
        -Dqcam=disabled -Dlc-compliance=disabled -Dpycamera=disabled -Dtest=false -Ddocumentation=disabled \
        -Dtracing=disabled \
 && ninja -C /src/libcamera/build \
 && DESTDIR=/opt/rpi-install meson install -C /src/libcamera/build

FROM ${BASE_IMAGE} AS libcamera-build-0
RUN mkdir -p /opt/rpi-install/usr/local

FROM libcamera-build-${LIBCAMERA_RPI} AS libcamera-build

# --- Main image --------------------------------------------------------------------------------------------------
FROM ${BASE_IMAGE}

ARG ORT_GPU=0

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    TZ=Etc/UTC

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        sudo curl ca-certificates gnupg lsb-release git locales tzdata \
        bash-completion less nano \
 && locale-gen en_US.UTF-8 \
 && rm -rf /var/lib/apt/lists/*

COPY scripts/setup_env.sh /usr/local/bin/setup_env.sh

# System part as root: ROS 2, deps, XRCE Agent, ONNX Runtime
RUN if [ "${ORT_GPU}" = "1" ]; then GPU_FLAG=--gpu; else GPU_FLAG=; fi \
 && /usr/local/bin/setup_env.sh ${GPU_FLAG} \
 && rm -rf /var/lib/apt/lists/*

# Raspberry Pi libcamera (empty copy unless LIBCAMERA_RPI=1) + the runtime libraries it links against.
# ARG declared here, not at the top, so changing it does not re-run the ROS layer above.
ARG LIBCAMERA_RPI=0
COPY --from=libcamera-build /opt/rpi-install/usr/local/ /usr/local/
RUN if [ "${LIBCAMERA_RPI}" = "1" ]; then \
        apt-get update \
     && apt-get install -y --no-install-recommends libyaml-0-2 libgnutls30 libudev1 libevent-2.1-7 libevent-pthreads-2.1-7 libdrm2 \
            libjpeg-turbo8 libtiff5 libglib2.0-0 libssl3 libatomic1 openssl \
     && rm -rf /var/lib/apt/lists/* \
     && ldconfig; \
    fi
# libcamerasrc is installed outside GStreamer's default plugin directory
ENV GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0

# Non-root user with the host UID/GID so files written to the bind mount stay
# owned by the host user. Passwordless sudo is container-only. Created after
# the system layer so a different UID/GID doesn't re-run it (ARGs declared
# here for the same reason: a RUN depends on every ARG declared before it).
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} ${USERNAME} \
 && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
 && chmod 0440 /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
WORKDIR /home/${USERNAME}

RUN mkdir -p /home/${USERNAME}/ros2_ws/src /home/${USERNAME}/ros2_ws/build \
             /home/${USERNAME}/ros2_ws/install /home/${USERNAME}/ros2_ws/log \
             /home/${USERNAME}/ros2_ws/logs \
 && echo '[ -f ~/ros2_ws/install/setup.bash ] && source ~/ros2_ws/install/setup.bash' >> /home/${USERNAME}/.bashrc

WORKDIR /home/${USERNAME}/ros2_ws
CMD ["sleep", "infinity"]
