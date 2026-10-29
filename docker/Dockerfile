# Ubuntu 22.04 + ROS 2 Humble + Gazebo Harmonic + PX4 v1.16 SITL + ONNX Runtime
#
# CPU ONNX Runtime (default):
#   docker compose -f docker/compose.yaml build
# CUDA ONNX Runtime (YOLO on the GPU):
#   ORT_GPU=1 BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04 \
#     docker compose -f docker/compose.yaml build
#
# The repo is not copied in: it is bind-mounted at ~/ros2_ws/src at runtime.
ARG BASE_IMAGE=ubuntu:22.04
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

# System part as root: ROS 2, Gazebo, deps, XRCE Agent, ONNX Runtime
RUN if [ "${ORT_GPU}" = "1" ]; then GPU_FLAG=--gpu; else GPU_FLAG=; fi \
 && /usr/local/bin/setup_env.sh --no-px4 ${GPU_FLAG} \
 && rm -rf /var/lib/apt/lists/*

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

# PX4 as the user so its build tree and pip packages live in the user's home.
# Separate script/COPY so changes here don't invalidate the system layer above.
COPY scripts/setup_px4.sh /usr/local/bin/setup_px4.sh
USER ${USERNAME}
WORKDIR /home/${USERNAME}
RUN /usr/local/bin/setup_px4.sh \
 && sudo rm -rf /var/lib/apt/lists/*

# grass_world.sdf and run_swarm.sh come from the bind-mounted repo; the links
# resolve once the container starts with ~/ros2_ws/src mounted.
RUN ln -sf /home/${USERNAME}/ros2_ws/src/assets/gazebo_world/grass_world.sdf \
           /home/${USERNAME}/PX4-Autopilot/Tools/simulation/gz/worlds/grass_world.sdf \
 && ln -sf /home/${USERNAME}/ros2_ws/src/run_swarm.sh \
           /home/${USERNAME}/PX4-Autopilot/run_swarm.sh \
 && mkdir -p /home/${USERNAME}/ros2_ws/src /home/${USERNAME}/ros2_ws/build \
             /home/${USERNAME}/ros2_ws/install /home/${USERNAME}/ros2_ws/log \
             /home/${USERNAME}/ros2_ws/logs \
 && echo '[ -f ~/ros2_ws/install/setup.bash ] && source ~/ros2_ws/install/setup.bash' >> /home/${USERNAME}/.bashrc

WORKDIR /home/${USERNAME}/ros2_ws
CMD ["sleep", "infinity"]
