# Running in Docker

The project targets **Ubuntu 22.04 + ROS 2 Humble + PX4 v1.16**.
On any other host (for example Ubuntu 24.04) use this container. The repo stays on the
host and is bind-mounted into the container at `~/ros2_ws/src`: edit on the host, build
and run inside.

| Inside the container | Host side |
| --- | --- |
| `~/ros2_ws/src` | this repo (bind mount) |
| `~/ros2_ws/logs` | `./logs` in this repo: CSV statistics written by the nodes |
| `~/ros2_ws/{build,install,log}` | named volumes `pursuit_ws_*`, kept between container restarts |

## 1. One-time host setup

You need Docker Engine, the Docker Compose plugin and the NVIDIA Container Toolkit. GPU
access is used for YOLO when the image is built with `--gpu`.

```bash
# Docker Engine (official apt repository)
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Run docker without sudo
sudo usermod -aG docker "$USER"
```

After `usermod`, **log out and back in** (or reboot) so the `docker` group applies.
Until then you can use `newgrp docker` in a single terminal.

Check that it works:

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

> Being in the `docker` group is equivalent to root access on this machine. That is the
> usual trade-off for using Docker without sudo.

## 2. Build the image

```bash
docker/dev.sh build          # CPU ONNX Runtime (default)
docker/dev.sh build --gpu    # CUDA 12 + cuDNN 9 ONNX Runtime, YOLO runs on the GPU
```

The first build installs ROS 2, the workspace dependencies, the XRCE Agent and ONNX Runtime
(about 25 min). Later builds come from cache.

## 3. Start, stop and open a shell

```bash
docker/dev.sh up       # start in the background (also sets the X11 rule below)
docker/dev.sh shell    # open a bash shell inside; run as often as you like
docker/dev.sh down     # stop and remove the container; build volumes are kept
docker/dev.sh clean    # also delete the build/install/log volumes (full rebuild next time)
```

**X11:** `dev.sh` runs `xhost +SI:localuser:$USER`. This lets only your own user ID use
the display, and the container runs with that same ID. It does **not** open the display to
everyone the way `xhost +` does. To undo it: `xhost -SI:localuser:$USER`.

**VS Code:** "Dev Containers: Reopen in Container" uses `.devcontainer/devcontainer.json`,
which uses the same compose service.

## 4. Build the workspace (inside the container)

```bash
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## 5. Run (inside the container)

Terminal 1, the XRCE Agent. The pursuer's PX4 flight controller (`px4_1`) connects to it,
and the pursuer camera must publish `/camera/image`:

```bash
MicroXRCEAgent udp4 -p 8888
```

Terminal 2 (`docker/dev.sh shell`): detector and guidance in one launch:

```bash
ros2 launch uav_bringup bringup.launch.py                       # vision PNG
ros2 launch uav_bringup bringup.launch.py guidance:=rl
ros2 launch uav_bringup bringup.launch.py headless:=true        # no OpenCV window
```

Statistics CSVs appear on the host under `./logs/<package>/`.

### Telegram status message

`bringup.launch.py` starts `telegram_status.py`, which keeps **one** Telegram message up to
date (start time, current guidance/detector state, altitude/speed/range, timeline of key
events). Create a bot with `@BotFather`, then on the host (never commit it):

```bash
mkdir -p ~/.config && umask 077
printf 'TELEGRAM_BOT_TOKEN=<token>\nTELEGRAM_CHAT_ID=<chat id>\n' > ~/.config/uav_telegram.env
```

`compose.yaml` mounts that file read-only into the container. Without it the script does
nothing. Turn it off with `telegram:=false`.
