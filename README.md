# Autonomous Pursuit Drone
### Image-based Visual Servo Autonomous Pursuit Drone System (Autonomous Pursuit Drone with Image-based Visual Servo)

<div align="center">

**English** | [**中文**](README.zh-CN.md)

[![Bilibili](https://img.shields.io/badge/Bilibili-观看视频演示-ff69b4?style=for-the-badge&logo=bilibili)](https://www.bilibili.com/video/BV1M8QVYHE39/?spm_id_from=333.1387.homepage.video_card.click)
[![PX4](https://img.shields.io/badge/PX4-Autopilot-blue.svg)](https://px4.io/)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%2FFoxy-green.svg)](https://docs.ros.org/en/humble/)
[![TensorRT](https://img.shields.io/badge/TensorRT-Accelerated-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![YOLO11](https://img.shields.io/badge/YOLO-v11-yellow.svg)](https://github.com/ultralytics/ultralytics)

</div>

> This project is an experimental verification platform for autonomous drone pursuit tasks. It integrates visual perception, target detection, proportional navigation guidance (PNG) algorithms, and flight control methods. The project aims to provide a complete reference solution for autonomous drone pursuit, guidance algorithm research, and visual servo control, and is suitable for learning and academic research.
---

## Project Overview

Developed in the ROS 2 environment on top of the PX4 firmware, this system implements a closed loop from target discovery to pursuit. The main features include:

*   **Visual Target Detection**: Uses a trained YOLO model and a tracking model (LightTrack) to recognize and track drone targets in the field of view in real time.
*   **Proportional Navigation Guidance**: Generates pursuit trajectories based on the Proportional Navigation Guidance (PNG) law to achieve precise lead pursuit of dynamic targets.
*   **Data Analysis Tools**: Built-in kinematics and visual metrics recording scripts are provided for quantitative evaluation of guidance law accuracy and visual tracking stability.

---

## Simulation Demonstration

### 1. Full Dynamic Pursuit Process
<div align="center">
  <img src="assets/output.gif" alt="Pursuit dynamic demonstration" width="80%">
  <p><i>(The PNG algorithm predicts the target trajectory to achieve precise physical collision pursuit.)</i></p>
  <p><b>📺 <a href="https://www.bilibili.com/video/BV1sKBVBgEZ9/">Click here to watch the full HD demonstration video on Bilibili</a></b></p>
</div>

### 2. Small-Target Drone Detection Framework
<div align="center">
  <img src="assets/小目标无人机检测框架.png" alt="Small-target detection framework" width="80%">
  <p><i>(Vision processing pipeline optimized for drone "point targets".)</i></p>
</div>

---

## System Architecture and Logic

The system adopts a layered ROS 2 architecture, ensuring high flexibility and real-time performance:

<div align="center">
  <img src="assets/框架.png" alt="Architecture diagram" width="80%">
</div>

| Module | Description | Key Packages | Status/Notes |
| :--- | :--- | :--- | :--- |
| **Perception Layer** | Target detection, pixel error computation, line-of-sight angle extraction | `uav_vision_dectect`, `uav_vision_png` | **Current primary solution** |
| **Guidance Layer** | PNG guidance law computation, lead compensation, trajectory generation | `uav_png_pursuit` | **Pure PNG solution (does not rely on vision)** |
| **Learned Guidance** | Reinforcement learning based GRU policy guidance, replacing traditional PNG | `uav_rl_guidance` | 🆕 **RL solution (replaces vision_png)** |
| **Control Layer** | PX4 Offboard interface, velocity/attitude closed-loop control | `px4_msgs`, `px4_ros_com` | Core control foundation |
| **Earlier Solution** | Image-based visual servo control solution | `uav_ibvs_control` | **Deprecated (code kept for reference only)** |

---

## Quantitative Pursuit Performance Analysis

The following shows the system performance in typical pursuit tasks, which can serve as a reference baseline for algorithm optimization:

### Kinematic Performance
<div align="center">
  <table>
    <tr>
      <td><img src="assets/plots_output/1_3D_Trajectory.png" width="300px"><br><b>3D Pursuit Trajectory</b></td>
      <td><img src="assets/plots_output/2_Relative_Distance.png" width="300px"><br><b>Relative Distance Convergence</b></td>
      <td><img src="assets/plots_output/3_Velocity.png" width="300px"><br><b>Pursuer Velocity Vector</b></td>
    </tr>
    <tr>
      <td>Shows the lead pursuit in 3D space</td>
      <td>Verifies that the pursuit distance converges to &lt;0.2m</td>
      <td>Reflects the efficient use of thrust by the guidance law</td>
    </tr>
  </table>
</div>

### Visual Tracking Performance
<div align="center">
  <table>
    <tr>
      <td><img src="assets/plots_output/4_LOS_PNG_Angles.png" width="300px"><br><b>Line-of-Sight (LOS) Angle Evolution</b></td>
      <td><img src="assets/plots_output/5_Pixel_Error.png" width="300px"><br><b>Visual Center Tracking Error</b></td>
      <td><img src="assets/plots_output/6_2D_Top_View.png" width="300px"><br><b>2D Top-Down Pursuit Path</b></td>
    </tr>
    <tr>
      <td>Convergence stability analysis of the guidance law</td>
      <td>Robustness of the detection algorithm during dynamic motion</td>
      <td>Typical lead compensation effect demonstration</td>
    </tr>
  </table>
</div>

---

## Quick Start

### 1. Environment

| Component | Version |
| :--- | :--- |
| OS | Ubuntu 22.04 (any other host: use Docker, see below) |
| ROS 2 | Humble |
| PX4-Autopilot | v1.16.2 (must match the `px4_msgs` submodule, `release/1.16`) |
| Micro-XRCE-DDS Agent | v2.4.3 |
| ONNX Runtime | 1.20.1 (CPU, or GPU with CUDA 12 + cuDNN 9) in `/usr/local` |

### 2. Get the code

```bash
git clone --recursive <this repo> ~/ros2_ws/src
# already cloned without --recursive?  cd ~/ros2_ws/src && git submodule update --init
```

`px4_msgs` and `px4_ros_com` are submodules. The workspace does not build without them.

### 3a. Fresh machine with Docker (recommended, works on any Linux host)

Full details, including host setup for Docker and the NVIDIA Container Toolkit, are in
[docs/DOCKER.md](docs/DOCKER.md).

```bash
cd ~/ros2_ws/src
docker/dev.sh build --gpu      # or without --gpu for CPU-only ONNX Runtime
docker/dev.sh up
docker/dev.sh shell            # every following command runs inside this shell
```

### 3b. Fresh Ubuntu 22.04 machine without Docker

```bash
cd ~/ros2_ws/src
scripts/setup_env.sh            # add --gpu for the CUDA ONNX Runtime; uses sudo
```

### 3c. Onboard Raspberry Pi 5

Camera, detector and guidance on the drone itself: see [docs/RASPBERRY_PI.md](docs/RASPBERRY_PI.md)
(`uav_camera`, camera profiles, PX4 over UART, CPU-only ONNX Runtime).

### 4. Build

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### 5. Run a pursuit

**Terminal 1: autopilot link.** The nodes expect the pursuer's PX4 flight controller on the ROS 2
graph as `/px4_1/...`, reachable through the XRCE Agent, and the pursuer camera on `/camera/image`
(1920x1080, `sensor_msgs/Image`; `camera:=true` starts `uav_camera` for it).

```bash
MicroXRCEAgent udp4 -p 8888
```

**Terminal 2: detector and guidance in one launch.**

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch uav_bringup bringup.launch.py                                   # vision PNG
ros2 launch uav_bringup bringup.launch.py guidance:=rl                      # RL (GRU) policy
ros2 launch uav_bringup bringup.launch.py guidance:=gps_png                 # GPS PNG baseline (no vision)
ros2 launch uav_bringup bringup.launch.py headless:=true                    # no OpenCV window
```

| Argument | Values | Default |
| :--- | :--- | :--- |
| `guidance` | `png` (`uav_vision_png`), `rl` (`uav_rl_guidance`), `gps_png` (`uav_png_pursuit`) | `png` |
| `pursuit_mix` | `0.0` = PNG ... `1.0` = pure pursuit (stationary target) | `0.0` |
| `guidance_delay` | seconds before the guidance node starts | `0.0` |
| `headless` | `true`: no OpenCV window; annotated frames are published on `/camera_detect_image` | `false` |
| `csv_path` | statistics CSV path; empty = default below | `""` |

Statistics are written to `~/ros2_ws/logs/<package>/` (in Docker this is `./logs/` in the repo
on the host). Analyse them with `assets/vpng_plot.py`.

**PX4 setup the nodes rely on** (on the flight controller):

| Requirement | Why | Where it's handled |
| :--- | :--- | :--- |
| `/fmu/out/hover_thrust_estimate` published over DDS | `uav_rl_guidance` only leaves `TAKE_OFF` after receiving it. `uav_vision_png` does not need it: without it, takeoff ends after holding `standby_altitude` for `takeoff_hold_s`. PX4 v1.16 doesn't publish it by default | add `- topic: /fmu/out/hover_thrust_estimate` / `type: px4_msgs::msg::HoverThrustEstimate` under `publications:` in `src/modules/uxrce_dds_client/dds_topics.yaml` and build the firmware |
| `NAV_DLL_ACT=0` | Without a ground station (QGroundControl), PX4 v1.16 refuses to arm. | set it on each vehicle (airframe or `param set`) |
| Default height source (barometer) | With `EKF2_HGT_REF=2` (GPS height), the global altitude never becomes valid, and arming is denied | keep the default |

### 6. Running nodes individually

The single launch above is equivalent to the following. Use these when you want to restart one
node at a time.

```bash
ros2 run uav_vision_dectect uav_vision_dectect --ros-args -p headless:=true
ros2 launch uav_vision_png vision_png.launch.py      # or: ros2 launch uav_rl_guidance rl_guidance.launch.py
```

> **Parameter priority** for `uav_vision_png` and `uav_rl_guidance`: launch CLI > `config/params.yaml` > defaults in code.
> `ros2 run` does **not** load `params.yaml`. Use `ros2 launch`, or pass `--ros-args -p name:=value`.
> Use `ros2 param get /uav_vision_png <param_name>` to inspect the value in effect.

**Paths** (all are ROS parameters; an empty value means the default):

| Node | Parameter | Default |
| :--- | :--- | :--- |
| `uav_vision_dectect` | `yolo_model_path` | `share/uav_vision_dectect/model/yolov5/GDUT_UAV.onnx` |
| `uav_vision_dectect` | `lighttrack_init_model`, `lighttrack_update_model` | `share/uav_vision_dectect/model/light_track/lighttrack_{init,update}` (no `.onnx`) |
| `uav_rl_guidance` | `model_path` | `share/uav_rl_guidance/models/policy.onnx` |
| `uav_vision_png` / `uav_rl_guidance` / `uav_png_pursuit` | `csv_path` | `~/ros2_ws/logs/<package>/*.csv` |

**RL guidance** (`uav_rl_guidance`) is a GRU policy trained with BC + PPO. It uses the same topics,
state machine and CSV format as `uav_vision_png`. Useful options:
`fallback_png:=true` (A/B baseline: built-in PNG only) and `bench_test:=true` (skip takeoff). If the
policy outputs invalid commands, a watchdog switches to the built-in PNG. Training code:
[AeroIntercept](https://github.com/Eaglewzw/AeroIntercept). To re-export the model, run
`python3 uav_rl_guidance/src/export_onnx.py`.

---

## Yangi OS dan keyin loyihani tiklash (Restore guide)

Bu bo'lim OS qayta o'rnatilgandan keyin loyihani noldan ishga tushirish uchun. Loyiha **private** GitHub repo'da saqlanadi.

### 1. Repo'da NIMA YO'Q (qo'lda tiklanadi)

`.gitignore` yoki xavfsizlik sababli repo'ga tushmaydigan narsalar:

| Narsa | Joyi | Izoh |
| :--- | :--- | :--- |
| `docker/.env` | repo ichida, gitignored | Host kamera yo'li (quyida 4-qadam) |
| `~/.config/uav_telegram.env` | repo **tashqarisida** | Telegram bot token. **Secret**, repo'ga qo'yilmaydi. Parol menejeri yoki shifrlangan joyda saqlang |
| `logs/` | repo ichida, gitignored | Uchish loglari va CSV. Kerak bo'lsa alohida arxivlang |
| `*.engine` | gitignored | TensorRT engine'lar, qayta quriladi |
| `uav_vision_dectect/model/aerial/aerial_s_v1.onnx` (38 MB) | gitignored | Repo'ga `git add -f` bilan majburan qo'shilgan. `.pt` fayli repo'dan tashqarida, uni alohida zaxiralang |
| **`~/Desktop/Projects/models/`** (ichida `aerial_s_v1.pt`) | repo'dan tashqarida | `uav_vision_dectect/config/params.yaml` dagi `aerial_pt_path` shu yo'lga qattiq bog'langan. Yangi OS da papkani xuddi shu joyga qaytaring yoki `aerial_pt_path` ni yangilang (username boshqa bo'lsa albatta) |
| `~/yolo_retrain`, `~/.venvs` | home papka | YOLO qayta o'qitish ishlari va Python venv'lar. Alohida zaxiralang (repo'da emas) |
| SSH kalit / `gh` login | `~/.ssh`, `~/.config/gh` | Yangi OS da qayta sozlanadi (2-qadam) |

### 2. Yangi OS: asosiy vositalar

```bash
sudo apt update && sudo apt install -y git curl
# NVIDIA drayver (GPU uchun) o'rnatilgan bo'lishi kerak. Tekshirish:
nvidia-smi

# GitHub CLI: https://github.com/cli/cli/blob/trunk/docs/install_linux.md
git config --global user.name  "Temurkhan"
git config --global user.email "<sizning-email>"
gh auth login            # GitHub.com -> SSH yoki HTTPS -> brauzer orqali
```

### 3. Kodni olish

Submodule'lar (`px4_msgs`, `px4_ros_com`) PX4 `release/1.16` ga pin qilingan, `--recursive` shart.

```bash
git clone --recursive git@github.com:Temurkhann/Autonomous-Intercept-Drone.git ~/ros2_ws/src
cd ~/ros2_ws/src
git checkout perception-stability      # oxirgi ishlagan branch
# --recursive unutilgan bo'lsa: git submodule update --init
```

(Docker bind-mount repo joyiga bog'liq emas, `~/Desktop/Projects/...` ga ham clone qilsa bo'ladi.)

### 4. Host konfiguratsiyasi (qo'lda yaratiladi)

```bash
cd ~/ros2_ws/src

# Kamera: USB "Wed Camera" -> konteynerda /dev/video0
cat > docker/.env <<'EOF2'
CAMERA_DEV=/dev/v4l/by-id/usb-Wed_Camera_Wed_Camera_20240420112206-video-index0
EOF2
# Kamera ulangan bo'lishi shart. Yo'lni tekshirish: ls /dev/v4l/by-id/

# Telegram bot (ixtiyoriy, bo'lmasa script hech narsa qilmaydi; o'chirish: telegram:=false)
mkdir -p ~/.config && umask 077
printf 'TELEGRAM_BOT_TOKEN=<token>\nTELEGRAM_CHAT_ID=<chat id>\n' > ~/.config/uav_telegram.env
```

> `compose.yaml` `~/.config/uav_telegram.env` ni mount qiladi. Fayl bo'lmasa, docker papka sifatida yaratib yuboradi va xato beradi, shuning uchun bo'sh bo'lsa ham `touch ~/.config/uav_telegram.env` qiling.

### 5. Docker o'rnatish (Docker Engine + NVIDIA Container Toolkit)

Buyruqlarning to'liq ro'yxati: [docs/DOCKER.md](docs/DOCKER.md), 1-bo'lim. Qisqasi: Docker Engine, compose plugin, `nvidia-container-toolkit`, `sudo usermod -aG docker $USER`, keyin **logout/login**. Tekshirish:

```bash
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
```

### 6. Build va ishga tushirish

```bash
cd ~/ros2_ws/src
docker/dev.sh build --gpu     # birinchi marta ~25 daqiqa (GPU yo'q bo'lsa --gpu siz)
docker/dev.sh up
docker/dev.sh shell           # quyidagilar konteyner ichida

cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash

MicroXRCEAgent udp4 -p 8888                         # 1-terminal
ros2 launch uav_bringup bringup.launch.py           # 2-terminal (docker/dev.sh shell)
```

Docker'siz Ubuntu 22.04 uchun: `scripts/setup_env.sh [--gpu]`.

### 7. Versiyalar (o'zgartirmang)

ROS 2 Humble, PX4 v1.16.2 (`px4_msgs` `release/1.16`), Micro-XRCE-DDS Agent v2.4.3, ONNX Runtime 1.20.1, Ubuntu 22.04 konteyner. Bularning hammasi `docker/Dockerfile` va `scripts/setup_env.sh` da qotirilgan.

### 8. OS o'chirishdan OLDIN zaxiralash ro'yxati (checklist)

Avtomatik zaxira: `bash scripts/backup_before_wipe.sh /media/<flesh>/drone-backup` (qo'shimcha: `--with-secrets` bilan `~/.ssh` va Telegram env ham arxivga kiradi). Natija `drone-backup-<sana>.tar.gz` fayli. Uni shifrlangan joyda saqlang. Tiklash: `tar xzf drone-backup-*.tar.gz -C ~`.

Repo faqat kodni saqlaydi. Quyidagilarni alohida flash/disk/bulutga nusxalang:

- [ ] `~/.ssh/` (SSH kalitlar). Yoki yangi OS da yangi kalit yaratib GitHub'ga qo'shing
- [ ] `~/.config/uav_telegram.env` (Telegram token, secret)
- [ ] `~/yolo_retrain/` (YOLO qayta o'qitish ishlari) va `~/.venvs/`
- [ ] aerial modelning `.pt` fayli (repo'da faqat `.onnx` bor)
- [ ] `logs/` (uchish loglari, kerak bo'lsa)
- [ ] `~/.gitconfig`, VS Code sozlamalari (Settings Sync yoqilgan bo'lsa shart emas)
- [ ] Boshqa loyihalar (`~/creatio`, `~/open-crm`, `~/RiderProjects` va h.k.) alohida repo yoki zaxirada

### 9. Tekshiruv (yangi OS da hammasi ishlaganini bilish)

```bash
nvidia-smi                                             # drayver ishlayaptimi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi     # Docker + GPU
ls /dev/v4l/by-id/                                     # kamera ko'rinyaptimi
cd ~/ros2_ws/src && git submodule status               # px4_msgs, px4_ros_com bor
docker/dev.sh build --gpu && docker/dev.sh up          # image qurilishi
```

### 10. Git remote'lar haqida

Asl loyiha: `Eaglewzw/Autonomous-Intercept-Drone`. Bu repo (`Temurkhann/Autonomous-Intercept-Drone`) uning private nusxasi; yangilanishlarni olish uchun `upstream` remote qo'shish mumkin:

```bash
git remote add upstream https://github.com/Eaglewzw/Autonomous-Intercept-Drone.git
```

---

---

> **Project Maintainer's Note**: If you need more details about the algorithm derivation (PNG), please refer to the `include/` header files in each package or contact the development team.
