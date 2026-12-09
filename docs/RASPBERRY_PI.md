# Raspberry Pi 5 bortida ishlatish

Butun tizim dron bortidagi Raspberry Pi 5 da ishlaydi. Kamera kadrlarni oladi, Pi ichidagi model
(`aerial_s_v1`, ONNX Runtime CPU) nishonni topadi, treker va guidance (`uav_vision_png`) esa PX4 ga
offboard buyruq beradi.

```
 Kamera (CSI yoki USB) ──► uav_camera ──/camera/image──► uav_vision_dectect ──/camera_detect_result──► uav_vision_png
                                                              ▲                    /target_state           │
 Pixhawk (PX4) ◄──UART── MicroXRCEAgent ◄── /px4_1/fmu/in/* ─┼──────────────────────────────────────────┘
               ──────────────────────────► /px4_1/fmu/out/* ─┘ (odometriya, holat)
```

## 0. Tavsiya etilgan yo'l: Raspberry Pi OS + Docker

Pi 5 uchun Raspberry Pi OS (Bookworm, **64-bit**) host sifatida olinadi: yadro, CSI drayverlari (RP1, PiSP) va
kamera shu yerda tayyor keladi. ROS 2 Humble, ONNX Runtime va loyiha **Docker konteynerida** (Ubuntu 22.04) ishlaydi.
Ubuntu'ning libcamera'si Pi 5 ISP sini bilmagani uchun, konteyner image'iga Raspberry Pi'ning libcamera fork'i
(`libpisp` + `libcamera` + GStreamer `libcamerasrc`) manbadan build qilinadi (`docker/Dockerfile`, `LIBCAMERA_RPI=1`).
Pi'da build ~30-60 min oladi (bir marta; keyin keshlanadi).

| Masala | Holat |
| :--- | :--- |
| **Tezlik** | `aerial_s_v1` (YOLO26s, 640) CPU'da og'ir. x86 noutbuk CPU'sida (4 thread) bitta kadr ~100 ms oldi. Pi 5 da bundan bir necha marta sekinroq bo'lishi kutiladi, ya'ni bir necha fps. Bu quvish uchun yetarli emas. 3-bo'limdagi o'lchovni Pi'da bajaring, keyin kichik model (YOLO26n) yoki INT8 kvantlash haqida qaror qiling. |
| **USB kamera** | Konteynersiz ham, konteynerda ham V4L2 orqali ishlaydi (`v4l2-ctl --list-devices`). Pi'da `compose.pi.yaml` konteynerni privileged qiladi, shuning uchun `CAMERA_DEV` kerak emas: `source: /dev/video0`. |
| **Ubuntu 22.04'ni to'g'ridan-to'g'ri Pi 5 ga o'rnatish** | Qo'llab-quvvatlanmaydi (Pi 5 uchun rasmiy image 23.10 dan). Ishlatmang; kerak bo'lsa 24.04 + Jazzy alohida ish. |

### 0.1. Hostni tayyorlash (Raspberry Pi OS, bir marta)

```bash
sudo apt update && sudo apt full-upgrade -y        # Pi 5 yadrosi va libcamera yangi bo'lsin
sudo reboot
# Docker Engine + Compose plugin: https://docs.docker.com/engine/install/debian/  (Compose >= 2.24.4 kerak)
sudo usermod -aG docker "$USER"                    # keyin qayta kiring
```

**Kamerani avval hostda tekshiring** (konteynerdan oldin; shu ishlamasa konteynerda ham ishlamaydi):
```bash
rpicam-hello --list-cameras                        # IMX477 ko'rinishi kerak
rpicam-still -o /tmp/test.jpg --nopreview
```
Ro'yxat bo'sh bo'lsa: `/boot/firmware/config.txt` da `camera_auto_detect=1` (default) tekshiring. Aniqlanmasa
`dtoverlay=imx477` qo'shing (Pi 5 da ikkinchi CSI port uchun `dtoverlay=imx477,cam0`) va qayta yuklang
(`sudo reboot`). Kabel Pi 5 uchun 22-pin "mini" FFC bo'lishi kerak.

UART (Pixhawk) uchun `config.txt` ga `dtparam=uart0=on`, so'ng `sudo reboot`; konsol serial'ni o'chiring
(`sudo raspi-config` → Interface Options → Serial Port: login shell **No**, serial hardware **Yes**).

### 0.2. Image build va ishga tushirish

```bash
git clone --recursive <repo> ~/ros2_ws/src
cd ~/ros2_ws/src
mkdir -p ~/.config && touch ~/.config/uav_telegram.env   # bo'lmasa Docker shu nomda papka yaratib qo'yadi
docker/dev.sh build        # aarch64 da compose.pi.yaml o'zi ulanadi: libcamera fork image ichida build bo'ladi
docker/dev.sh up
docker/dev.sh camera       # konteyner ichida: cam --list va libcamerasrc (exposure-time, analogue-gain bor bo'lishi kerak)
docker/dev.sh shell        # keyingi barcha buyruqlar shu shell ichida
```
`docker/dev.sh camera` kamerani ko'rsatmasa: hostdagi `rpicam-hello --list-cameras` ni qayta tekshiring, keyin
`ls -l /dev/media* /dev/dma_heap` konteyner ichida ko'rinishini va `/run/udev` ulanganini (`compose.pi.yaml`).

### 0.3. Konteyner ichida (1-bo'limdagi qadamlarning o'rniga)

`setup_env.sh` va ONNX Runtime image'da tayyor; qolgani konteyner shell'ida:

```bash
cd ~/ros2_ws
MAKEFLAGS=-j2 colcon build --symlink-install --parallel-workers 2
source install/setup.bash
```
Shundan keyin 2-5 bo'limlar shu konteyner ichida bajariladi. `MicroXRCEAgent` ham konteynerda
(`/dev/ttyAMA0` ga `dialout` guruhi orqali ruxsat bor).

## 1. O'rnatish (Docker'siz, faqat Ubuntu 22.04 ishlayotgan Pi'da)

```bash
git clone --recursive <repo> ~/ros2_ws/src
cd ~/ros2_ws/src
scripts/setup_env.sh            # aarch64 ni o'zi aniqlaydi: ONNX Runtime aarch64 (CPU), kamera vositalari
# CSI kamera uchun libcamera fork'ini o'zingiz build qiling (docker/Dockerfile dagi libcamera-build-1 bosqichi:
# libpisp + libcamera, -Dpipelines=rpi/pisp -Dgstreamer=enabled); apt'dagi libcamera Pi 5 da ishlamaydi.

cd ~/ros2_ws
source /opt/ros/humble/setup.bash
MAKEFLAGS=-j2 colcon build --symlink-install --parallel-workers 2   # px4_msgs katta: -j4 da RAM tugashi mumkin
source install/setup.bash
```

## 2. PX4 (Pixhawk) ni ulash

1. Pixhawk TELEM2 portini Pi'ning UART'iga ulang (TX↔RX, GND). Pi'da `/dev/ttyAMA0` ishlatiladi:
   `/boot/firmware/config.txt` ga `dtparam=uart0=on` qo'shing.
2. PX4 parametrlari:

   | Parametr | Qiymat | Nima uchun |
   | :--- | :--- | :--- |
   | `UXRCE_DDS_CFG` | TELEM2 | uXRCE-DDS mijozi shu portda |
   | `SER_TEL2_BAUD` | 921600 | |
   | `NAV_DLL_ACT` | 0 | yer stansiyasisiz arm qilish (offboard) |
   | `EKF2_HGT_REF` | barometr (default) | GPS balandligida arm rad etildi |

3. Topic'lar `/px4_1/...` nomida chiqishi kerak. PX4 tomonida namespace beriladi, masalan SD kartadagi
   `etc/extras.txt` orqali (port nomi platformaga qarab farq qiladi):
   `uxrce_dds_client stop` va `uxrce_dds_client start -t serial -d /dev/ttyS3 -b 921600 -n px4_1`.
4. **`/fmu/out/hover_thrust_estimate`** endi majburiy emas. U kelmasa, takeoff quyidagicha tugaydi:
   dron arm bo'lgan va `standby_altitude` dan ±0.5 m ichida `takeoff_hold_s` (2 s) turgan bo'lsa.
   Agar topic kerak bo'lsa, uni `src/modules/uxrce_dds_client/dds_topics.yaml` ga qo'shib, o'z platangiz uchun
   firmware build qiling (`publications:` ostiga `- topic: /fmu/out/hover_thrust_estimate`,
   `type: px4_msgs::msg::HoverThrustEstimate`).
5. **MAVLink system ID** endi `vehicle_status` dan avtomatik olinadi (`target_system: 0`). Haqiqiy Pixhawk'da
   bu `MAV_SYS_ID`, odatda 1.
6. Tekshiruv:
   ```bash
   MicroXRCEAgent serial --dev /dev/ttyAMA0 -b 921600
   ros2 topic hz /px4_1/fmu/out/vehicle_odometry
   ros2 topic echo --once /px4_1/fmu/out/vehicle_status_v1 | grep -E "system_id|pre_flight_checks_pass"
   ```

## 3. Kamera va model tezligi

**Kamera profili.** Detektor va guidance LOS burchaklarini fokus masofasidan hisoblaydi. Pikselda berilgan
barcha gain va limitlar ham unga bog'liq. Haqiqiy kameraga profil yarating:

```bash
python3 scripts/make_camera_profile.py my_cam --width 1280 --height 720 --hfov 66 --pitch 35 \
    --latency 0.06 --source libcamera --cpu --det-fps 5      # USB uchun: --source /dev/video0
colcon build --packages-select uav_bringup        # --symlink-install bo'lsa shart emas
```

- `--hfov`: chiqadigan tasvirning gorizontal ko'rish burchagi. Aniqroq natija uchun kalibrovka qilib, `--focal` bering.
- `--pitch`: kameraning korpusga nisbatan yuqoriga qiyaligi (gradus).
- `--latency`: kadr olinishidan `header.stamp` gacha bo'lgan kechikish.
- `--det-fps`: detektor Pi'da **haqiqatda** sekundiga nechta kadr ishlaydi (`detector_frames.csv`). Kadr soniga
  bog'liq chegaralar (`lost_max_misses`, `search_max_misses`, `sot_max_frames`) 60 fps uchun sozlangan; ular
  shu fps'ga masshtablanadi. `stale_timeout_s` ham uzaytiriladi: aks holda bitta sekin inference "kamera yo'q"
  deb hisoblanadi. Avval taxminiy qiymat bering, o'lchagandan keyin profilni qayta yarating.
- `--exposure-us 3000 --gain 6.0` (faqat `--source libcamera`): avto-ekspozitsiya o'chadi, ekspozitsiya qattiq 3 ms.
  Tez nishonda motion blur kamayadi, lekin kadr qorong'ilashadi: gain bilan bog'liq qiymatni yorug'likka qarab
  tanlang (profilga `libcamera_controls: "ae-enable=false exposure-time=3000 analogue-gain=6.0"` yoziladi).
  Property nomlari libcamera versiyasiga bog'liq: `gst-inspect-1.0 libcamerasrc`.
- `--cpu`: CUDA/TensorRT o'chiriladi, `relock_confirm_frames` 2 ga tushiriladi (kam fps).
- Tayyor misol: `uav_bringup/config/profiles/pi5_cam3.yaml` (Camera Module 3, 1280x720, HFOV 66°, 35°).
  Kamerangiz boshqacha bo'lsa, o'zingiznikini yarating.

**Kamerani alohida tekshirish.** Node'larni bringup'siz alohida ishga tushirganda Fast DDS profilini **har bir
terminalda** qo'ying. Aks holda default 512 KB'lik shared-memory segmenti 2.7 MB'lik kadrlarning yarmini yo'qotadi
(bringup buni o'zi qiladi):
```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=~/ros2_ws/install/uav_bringup/share/uav_bringup/config/fastdds_camera.xml
ros2 run uav_camera uav_camera --ros-args --params-file \
    install/uav_bringup/share/uav_bringup/config/profiles/my_cam.yaml
ros2 topic hz /camera/image
```

**Model tezligini Pi'da o'lchash** (bitta kadr uchun `ms`):
```bash
install/uav_vision_dectect/lib/uav_vision_dectect/aerial_detect_cli \
    install/uav_vision_dectect/share/uav_vision_dectect/model/aerial/aerial_s_v1.onnx cpu 0.3 frame1.jpg frame2.jpg
```
Ishlab turgan tizimda tezlik `logs/runs/latest/detector_frames.csv` faylidagi `yolo_ms` va `total_ms`
ustunlarida ko'rinadi.

## 4. Ishga tushirish

```bash
# 1-terminal: PX4 bilan aloqa
MicroXRCEAgent serial --dev /dev/ttyAMA0 -b 921600

# 2-terminal: kamera + detektor + guidance
ros2 launch uav_bringup bringup.launch.py profile:=my_cam camera:=true \
    headless:=true launch_on_detect:=true no_target_rtl_s:=30 speed_cmd:=5.0
```

**Jarayon (`launch_on_detect:=true`):**

```
WAIT_TARGET ──(detektor nishonni 3 ta yangi kadrda LOCKED)──► TAKE_OFF ──(arm, offboard, joyida ko'tarilish)──►
SEARCHING ──(LOCKED)──► PURSUIT ⇄ TRACK_LOST
     │ no_target_rtl_s dan uzoq nishonsiz ──► LAND (yoki RTL) buyrug'i ──► ABORTED
 istalgan holatda pilot pultdan rejimni almashtirsa / kill-switch / PX4 failsafe ──► ABORTED (boshqa buyruq yo'q)
```

1. **WAIT_TARGET:** dron yerda turadi. Node PX4 ga hech narsa yubormaydi.
2. **Launch:** detektor nishonni ketma-ket `launch_confirm_frames` (3) ta **yangi** kadrda tasdiqlasa, guidance
   arm qiladi, offboard'ga o'tadi va **turgan joyida** `standby_altitude` gacha ko'tariladi.
   PX4 preflight tekshiruvlari o'tmasa, launch qilinmaydi.
3. **Quvish:** mavjud PNG algoritmi bo'yicha.
4. **ABORTED:** pilot boshqaruvni olsa, node qayta arm qilmaydi va offboard'ga majburlamaydi. Qayta uchish uchun
   node'ni qayta ishga tushiring.

| Argument | Ma'nosi |
| :--- | :--- |
| `profile:=my_cam` | `uav_bringup/config/profiles/my_cam.yaml`: kamera, fokus, piksel gain'lari, faqat CPU |
| `camera:=true` | `uav_camera` node'ini ishga tushiradi |
| `headless:=true` | oyna yo'q. Belgilangan kadrlar `/camera_detect_image` ga chiqadi, ularni yerdan `rqt_image_view` bilan ko'rish mumkin |
| `launch_on_detect:=true` | yerda kutadi, nishon tasdiqlangandan keyin uchadi (`false`: darhol ko'tarilib, havoda qidiradi) |
| `no_target_rtl_s:=30` | 30 s nishonsiz qidirgandan keyin `no_target_action` bajariladi va guidance to'xtaydi (`0`: abadiy qidiradi) |
| `no_target_action:=land` | `land` (default): turgan joyiga qo'nadi. `rtl`: home (quvvat berilgan nuqta) ga qaytadi, GPS kerak |
| `speed_cmd:=5.0` | **quvish tezligi m/s. Default qiymat 83.3 (300 km/h)! Birinchi sinovlarda past qiymat bering** |

## 5. Xavfsiz sinash tartibi

0. `standby_altitude` (default 1.5 m) va `min_altitude` ni joyingizga moslang: `uav_vision_png/config/params.yaml`
   yoki profil fayli.
1. **Propellersiz, stendda:** kamera → detektor ishlashini tekshiring. Qo'lingizda dron rasmini yoki haqiqiy dronni
   ko'rsating va `/camera_detect_result` holati `LOCKED` ga o'tishini kuzating.
2. **RC kill-switch va offboard'dan chiqish** pultda sozlangan bo'lsin. Geofence va maksimal tezlik
   (`MPC_XY_VEL_MAX`) ham cheklangan bo'lsin.
3. **Birinchi parvoz:** nishonsiz uching, takeoff va qidirish (search) holatini tekshiring.
4. Keyin nishonni sekin harakatda va `speed_cmd` ni past qilib sinang. Tezlikni bosqichma-bosqich oshiring.
