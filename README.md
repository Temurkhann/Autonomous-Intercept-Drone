# Autonomous Intercept Drone
### Image-based Visual Servo Autonomous Intercept Drone System (Autonomous Intercept Drone with Image-based Visual Servo)

<div align="center">

**English** | [**中文**](README.zh-CN.md)

[![Bilibili](https://img.shields.io/badge/Bilibili-观看视频演示-ff69b4?style=for-the-badge&logo=bilibili)](https://www.bilibili.com/video/BV1M8QVYHE39/?spm_id_from=333.1387.homepage.video_card.click)
[![PX4](https://img.shields.io/badge/PX4-Autopilot-blue.svg)](https://px4.io/)
[![ROS2](https://img.shields.io/badge/ROS2-Humble%2FFoxy-green.svg)](https://docs.ros.org/en/humble/)
[![TensorRT](https://img.shields.io/badge/TensorRT-Accelerated-76B900.svg)](https://developer.nvidia.com/tensorrt)
[![YOLO11](https://img.shields.io/badge/YOLO-v11-yellow.svg)](https://github.com/ultralytics/ultralytics)

</div>

> This project is an experimental verification platform for autonomous drone interception tasks. It integrates visual perception, target detection, proportional navigation guidance (PNG) algorithms, and flight control methods. The project aims to provide a complete simulation reference solution for autonomous drone interception, guidance algorithm research, and visual servo control, and is suitable for learning and academic research.
---

## Project Overview

Developed in the ROS 2 environment and combined with the PX4 firmware and the Gazebo simulator, this system implements a closed loop from target discovery to simulated interception. The main features include:

*   **Visual Target Detection**: Uses a trained YOLO model and a tracking model (LightTrack) to recognize and track drone targets in the field of view in real time.
*   **Proportional Navigation Guidance**: Generates intercept trajectories based on the Proportional Navigation Guidance (PNG) law to achieve precise lead interception of dynamic targets.
*   **Simulation Verification System**: Built on PX4 software-in-the-loop (SITL), it supports offline algorithm verification and parameter tuning in the Gazebo environment.
*   **Data Analysis Tools**: Built-in kinematics and visual metrics recording scripts are provided for quantitative evaluation of guidance law accuracy and visual tracking stability.

---

## Simulation Demonstration

### 1. Full Dynamic Interception Process
<div align="center">
  <img src="assets/output.gif" alt="Interception dynamic demonstration" width="80%">
  <p><i>(The PNG algorithm predicts the target trajectory to achieve precise physical collision interception.)</i></p>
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
| **Guidance Layer** | PNG guidance law computation, lead compensation, trajectory generation | `uav_png_intercept` | **Pure PNG solution (does not rely on vision)** |
| **Learned Guidance** | Reinforcement learning based GRU policy guidance, replacing traditional PNG | `uav_rl_guidance` | 🆕 **RL solution (replaces vision_png)** |
| **Control Layer** | PX4 Offboard interface, velocity/attitude closed-loop control | `uav_vehicle_controller`, `px4_ros_com` | Core control foundation |
| **Simulation Layer** | Target drone dynamics simulation, multiple motion mode support, intercept environment generation | `uav_target_sim` | Simulation support |
| **Earlier Solution** | Image-based visual servo control solution | `uav_ibvs_control` | **Deprecated (code kept for reference only)** |

---

## Quantitative Interception Performance Analysis

The following shows the system performance in typical interception tasks, which can serve as a reference baseline for algorithm optimization:

### Kinematic Performance
<div align="center">
  <table>
    <tr>
      <td><img src="assets/plots_output/1_3D_Trajectory.png" width="300px"><br><b>3D Interception Trajectory</b></td>
      <td><img src="assets/plots_output/2_Relative_Distance.png" width="300px"><br><b>Relative Distance Convergence</b></td>
      <td><img src="assets/plots_output/3_Velocity.png" width="300px"><br><b>Interceptor Velocity Vector</b></td>
    </tr>
    <tr>
      <td>Shows the lead interception in 3D space</td>
      <td>Verifies that the intercept distance converges to &lt;0.2m</td>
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
      <td><img src="assets/plots_output/6_2D_Top_View.png" width="300px"><br><b>2D Top-Down Interception Path</b></td>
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
| Gazebo | Harmonic (gz-sim 8) + `ros-humble-ros-gzharmonic` |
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

PX4 v1.16.2 is already built inside the image at `~/PX4-Autopilot`. `grass_world.sdf`
and `run_swarm.sh` are linked into it automatically.

### 3b. Fresh Ubuntu 22.04 machine without Docker

```bash
cd ~/ros2_ws/src
scripts/setup_env.sh            # add --gpu for the CUDA ONNX Runtime; uses sudo
# one-time: give PX4 the world file and the launcher
ln -sf ~/ros2_ws/src/assets/gazebo_world/grass_world.sdf ~/PX4-Autopilot/Tools/simulation/gz/worlds/
ln -sf ~/ros2_ws/src/run_swarm.sh ~/PX4-Autopilot/
```

### 4. Build

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### 5. Run an interception

**Terminal 1: PX4 SITL.** This starts Gazebo, both drones (`px4_1` interceptor with camera,
`px4_2` target), the XRCE Agent and the camera bridge. It returns control only after every
part reports ready.

```bash
cd ~/PX4-Autopilot && ./run_swarm.sh
```

**Terminal 2: target, detector and guidance in one launch.**

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch uav_bringup bringup.launch.py                                   # vision PNG, circle target
ros2 launch uav_bringup bringup.launch.py motion_mode:=sinusoidal max_range:=10.0
ros2 launch uav_bringup bringup.launch.py guidance:=rl                      # RL (GRU) policy
ros2 launch uav_bringup bringup.launch.py guidance:=gps_png                 # GPS PNG baseline (no vision)
ros2 launch uav_bringup bringup.launch.py headless:=true                    # no OpenCV window
```

| Argument | Values | Default |
| :--- | :--- | :--- |
| `guidance` | `png` (`uav_vision_png`), `rl` (`uav_rl_guidance`), `gps_png` (`uav_png_intercept`) | `png` |
| `motion_mode` | `circle`, `sinusoidal`, `random_walk` | `circle` |
| `max_range` | target movement range (m) | `10.0` |
| `headless` | `true`: no OpenCV window; annotated frames are published on `/camera_detect_image` | `false` |
| `csv_path` | statistics CSV path; empty = default below | `""` |

Statistics are written to `~/ros2_ws/logs/<package>/` (in Docker this is `./logs/` in the repo
on the host). Analyse them with `assets/vpng_plot.py`.

**PX4 setup the nodes rely on.** `scripts/setup_px4.sh` and `run_swarm.sh` handle all of this. If
you use your own PX4 checkout, you have to do it yourself:

| Requirement | Why | Where it's handled |
| :--- | :--- | :--- |
| `/fmu/out/hover_thrust_estimate` published over DDS | `uav_vision_png` and `uav_rl_guidance` only leave `TAKE_OFF` after receiving it. PX4 v1.16 doesn't publish it by default | `setup_px4.sh` adds it to `src/modules/uxrce_dds_client/dds_topics.yaml`, then rebuilds |
| `NAV_DLL_ACT=0` on both instances | Without a ground station (QGroundControl), PX4 v1.16 refuses to arm. The x500 airframe overrides the `PX4_PARAM_*` value, so it's set at runtime | `run_swarm.sh` sets it with `px4-param` once both drones are up |
| Default height source (barometer) | With `EKF2_HGT_REF=2` (GPS height), `px4_1`'s global altitude never becomes valid, and arming is denied | `run_swarm.sh` no longer sets it |

> **Arming denied after updating from an older `run_swarm.sh`?** PX4 SITL keeps parameters between runs.
> Delete `~/PX4-Autopilot/build/px4_sitl_default/rootfs/*/parameters*.bson` once, then start again.

**Target motion modes**:

| Parameter | Motion Mode | Kinematic Formula | Characteristics |
| :--- | :--- | :--- | :--- |
| `circle` | Uniform circular | R=5m, w=0.5rad/s | Default mode, uniform circular motion with a radius of 5m |
| `sinusoidal` | Sinusoidal maneuver | a=0.5*sin(0.5t) m/s<sup>2</sup> | Forward uniform 1m/s + lateral sinusoidal acceleration, periodic evasion |
| `random_walk` | Random walk | v(t+dt) = v(t) + N(0, 0.2) | Random velocity perturbation, speed limited to 3m/s, irregular escape |

### 6. Running nodes individually

The single launch above is equivalent to the following. Use these when you want to restart one
node at a time.

```bash
ros2 launch uav_target_sim target_sim.launch.py motion_mode:=random_walk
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
| `uav_vision_png` / `uav_rl_guidance` / `uav_png_intercept` | `csv_path` | `~/ros2_ws/logs/<package>/*.csv` |

**RL guidance** (`uav_rl_guidance`) is a GRU policy trained with BC + PPO. It uses the same topics,
state machine and CSV format as `uav_vision_png`. Useful options:
`fallback_png:=true` (A/B baseline: built-in PNG only) and `bench_test:=true` (skip takeoff). If the
policy outputs invalid commands, a watchdog switches to the built-in PNG. Training code:
[AeroIntercept](https://github.com/Eaglewzw/AeroIntercept). To re-export the model, run
`python3 uav_rl_guidance/src/export_onnx.py`.

**BC data collection** (recording PNG flights for behaviour cloning):
`uav_bc_recorder/launch_bc_collection.sh [circle|sinusoidal|random_walk] [out_dir] [max_duration]`.

---

---

> **Project Maintainer's Note**: If you need more details about the algorithm derivation (PNG), please refer to the `include/` header files in each package or contact the development team.
