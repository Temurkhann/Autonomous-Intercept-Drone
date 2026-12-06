# Autonomous-Intercept-Drone — To'liq kod tahlili (Code Review)

**Sana:** 2026-10-30
**Commit:** `1198a7d` (branch `main`)
**Til:** O'zbekcha (kod, fayl nomlari va texnik atamalar inglizcha qoldirilgan)

---

## 0. Qamrov va halollik bayonoti

**O'qilgan fayllar (to'liq, qatorma-qator):** repodagi barcha 114 ta tracked fayldan barcha matnli fayllar:

| Modul | Fayllar |
| :--- | :--- |
| Root | `README.md`, `README.zh-CN.md`, `docs/DOCKER.md`, `run_swarm.sh`, `.gitmodules`, `.gitignore`, `.dockerignore`, `.devcontainer/devcontainer.json`, `.vscode/settings.json`, `.claude/settings.local.json` |
| Build / env | `docker/Dockerfile`, `docker/compose.yaml`, `docker/dev.sh`, `scripts/setup_env.sh`, `scripts/setup_px4.sh` |
| `uav_common_msg` | `CMakeLists.txt`, `package.xml`, `msg/Data.msg`, `msg/RectMsg.msg` |
| `uav_bringup` | `CMakeLists.txt`, `package.xml`, `launch/bringup.launch.py` |
| `uav_vision_dectect` | `CMakeLists.txt`, `package.xml`, `src/{main,uav_topic_subscrib,uav_control,yolo_detector,LightTrack}.cpp`, `include/uav_vision_dectect/*.hpp`, `include/light_track/{LightTrack,timer}.h` |
| `uav_vision_png` | `CMakeLists.txt`, `package.xml`, `config/params.yaml`, `launch/vision_png.launch.py`, `include/.../vision_png_control.hpp`, `src/vision_png_control.cpp` |
| `uav_rl_guidance` | `CMakeLists.txt`, `package.xml`, `README.md`, `config/params.yaml`, `launch/rl_guidance.launch.py`, `models/policy_meta.json`, `src/export_onnx.py`, `include/.../rl_guidance_node.hpp`, `src/rl_guidance_node.cpp` |
| `uav_png_pursuit` | `CMakeLists.txt`, `package.xml`, `include/.../png_control.hpp`, `src/png_control.cpp`, `pursuit_data.csv` (sarlavha) |
| `uav_target_sim` | `CMakeLists.txt`, `package.xml`, `launch/target_sim.launch.py`, `include/.../uav_target_sim.hpp`, `src/{main,uav_target_sim}.cpp` |
| `uav_vehicle_controller` | `CMakeLists.txt`, `package.xml`, `include/.../uav_vehicle_controller.{hpp,cpp}`, `src/main.cpp` |
| `uav_keyboard_control` | `CMakeLists.txt`, `package.xml`, `include/.../DroneKeyboardControl.h`, `src/main.cpp` |
| `uav_ibvs_control` | `CMakeLists.txt`, `package.xml`, `readme.md`, `src/params.yaml`, `src/kalman.cpp`, `include/los_control.hpp`, `src/los_control.cpp` |
| `uav_bc_recorder` | `package.xml`, `setup.py`, `setup.cfg`, `.gitignore`, `launch_bc_collection.sh`, `uav_bc_recorder/{__init__,recorder_node}.py` |
| `ros2_helloworld` | `CMakeLists.txt`, `package.xml`, `include/.../helloworld.h`, `src/main.cpp` |
| `assets` | `vpng_plot.py`, `vpng_plot.m`, `gazebo_world/grass_world.sdf`, CSV fayllarining sarlavhalari |

**O'qilmagan / tekshirib bo'lmagan qismlar (ochiq aytaman):**

- **Binar fayllar** (`*.onnx`, `*.onnx.data`, `policy.pt`, `*.png`, `*.jpg`, `output.gif`) — faqat nomi va hajmi ko'rildi, ichi tahlil qilinmadi.
- **Submodullar** `px4_msgs` (v1.16.2) va `px4_ros_com` — bular upstream PX4 kodi. Ular ko'rib chiqilmadi, faqat versiya pin'lari tekshirildi.
- **YOLO model output formati** — `yolo_detector.cpp` YOLOv5 formatini (`[1, N, 5+C]`) kutadi. Konteynerda `onnx` Python moduli yo'q, shuning uchun modelning haqiqiy output shape'ini tekshira olmadim.
- **SITL simulyatsiyasi ishga tushirilmadi** (Gazebo GUI kerak va ko'p vaqt oladi). Quyidagi xatti-harakat haqidagi xulosalar kodni o'qishga asoslangan, real parvozda kuzatilmagan.

**Tekshirilgan narsalar:**

- `pursuit-dev` konteynerida `colcon build`: **14 paket, hammasi muvaffaqiyatli**. Loyiha paketlari tozalab qayta kompilyatsiya qilindi: `-Wall -Wextra -Wpedantic` bilan **0 ta warning**.
- `colcon test` (faqat `ament_lint_auto` linterlari bor, unit test yo'q): loyiha paketlarida **89 ta ctest target, 33 tasi fail** (`cpplint`, `uncrustify`, `copyright`, `pep257`, `flake8`, `lint_cmake`). `cppcheck` hamma joyda skipped. Bu Phase 2 uchun **baseline**.

---

## 1. Loyiha xaritasi

### 1.1 Tillar va build tizimi

- **C++14/17** (asosiy tugunlar), **Python 3** (launch, BC recorder, plot), **Bash** (env/SITL skriptlar), **MATLAB** (plot), **SDF** (Gazebo world).
- Build: **ROS 2 Humble + colcon + ament_cmake / ament_python**. Docker image (`docker/Dockerfile`) Ubuntu 22.04 + Gazebo Harmonic + PX4 v1.16.2 + ONNX Runtime 1.20.1.
- Tashqi bog'liqliklar: `rclcpp`, `px4_msgs`, `cv_bridge`, OpenCV, ONNX Runtime (`/usr/local`), Eigen3, GeographicLib, OpenMP (talab qilinadi, lekin ishlatilmaydi — M-21 ga qarang).

### 1.2 Arxitektura (ma'lumot oqimi)

```
Gazebo (x500_depth kamera) --gz_bridge--> /camera/image
        |
        v
uav_vision_dectect  (YOLO ONNX + LightTrack ONNX)
   image_callback  --> uav_result_rect --(alohida thread, 60 Hz)--> /camera_detect_result (RectMsg)
        |
        v
[guidance, bittasi tanlanadi: uav_bringup guidance:=png|rl|gps_png]
   uav_vision_png   (vizual PNG, 200 Hz control + 40 Hz PNG)
   uav_rl_guidance  (GRU policy ONNX, 50 Hz control + 20 Hz policy, PNG fallback)
   uav_png_pursuit (GPS PNG, vizualsiz baseline, ~33 Hz)
        |  /px4_1/fmu/in/{offboard_control_mode, trajectory_setpoint, vehicle_command}
        v
MicroXRCEAgent (UDP 8888) <--> PX4 SITL px4_1 (pursuer)

uav_target_sim --> /px4_2/fmu/in/... --> PX4 SITL px4_2 (nishon)
uav_bc_recorder: kamera + detection + setpoint + GPS -> mp4 + CSV (BC dataset)
```

**Muhim:** bu loyihada **flight control, state estimation, motor/ESC output, IMU/GPS drayverlari yo'q** — hammasi PX4 ichida. Loyiha PX4 ustida ishlaydigan **Offboard guidance layer** hisoblanadi. Shuning uchun "control & estimation" bo'limi PID emas, guidance qonunlari, vizual tracker va PX4 bilan interfeysni baholaydi.

### 1.3 Entry pointlar

| Executable | Paket | Holati |
| :--- | :--- | :--- |
| `uav_vision_dectect` | detektor | Asosiy |
| `uav_vision_png` | vizual PNG | Asosiy (default) |
| `uav_rl_guidance` | RL guidance | Asosiy (muqobil) |
| `uav_png_pursuit` | GPS PNG | Baseline + BC teacher |
| `uav_target_sim` | nishon simulyatori | Asosiy |
| `uav_bc_recorder` | dataset yozuvchi | Yordamchi |
| `uav_vehicle_controller`, `uav_keyboard_control` | qo'lda boshqarish | Eski, xavfli (H-8, H-9) |
| `uav_ibvs_control` | IBVS | README bo'yicha "deprecated", lekin build qilinadi va install bo'ladi |
| `ros2_helloworld` | demo | Keraksiz |

---

## 2. Topilmalar

Format: **[ID] sarlavha** — Jiddiylik — Joy — Muammo — Nima uchun muhim — Tavsiya.
Jiddiylik shkalasi: **Critical** (parvozda halokat yoki boshqaruvni yo'qotishga olib kelishi mumkin), **High** (noto'g'ri xatti-harakat / xavfli holat), **Medium** (to'g'rilik yoki ishonchlilik), **Low** (sifat, hujjat, kosmetika).

### 2.1 Critical

#### [C-1] Eskirgan (stale) detection cheksiz qayta yuboriladi, guidance uni yangi deb qabul qiladi

- **Jiddiylik:** Critical
- **Joy:**
  - `uav_vision_dectect/src/uav_topic_subscrib.cpp:83-105` (publish thread), `:90` (`header.stamp = this->now()`)
  - `uav_vision_png/src/vision_png_control.cpp:107-137` (detect callback), `:262` (`time_diff_` hisoblanadi, lekin hech qayerda ishlatilmaydi)
  - `uav_rl_guidance/src/rl_guidance_node.cpp:672-702`
- **Muammo:**
  1. Detektor natijani image callback ichida emas, alohida 60 Hz thread'da, oxirgi `uav_result_rect` qiymatidan yuboradi. Agar kamera kadrlari to'xtasa (bridge yiqilsa, Gazebo qotib qolsa, kamera uzilsa), **oxirgi topilgan bbox har 16 ms da yangi `now()` timestamp bilan qayta yuboriladi**.
  2. Guidance tugunlari timestamp'ni umuman tekshirmaydi. `lost_frames_` faqat `width == -1` bo'lganda oshadi.
  3. Agar detektor tugunining o'zi yiqilsa, xabarlar umuman kelmaydi, `lost_frames_` hech qachon oshmaydi va `handle_pursuit()` oxirgi PNG burchaklari bo'yicha `speed_cmd` (5 m/s) gacha tezlikda **cheksiz** uchishda davom etadi.
- **Nima uchun muhim:** Bu pursuer'ning "arvoh" nishon ortidan cheksiz va hech qanday cheklovsiz uchib ketishiga olib keladi. Sensor nosozligi failsafe'ga aylanmaydi. Bu loyihadagi eng xavfli kamchilik.
- **Tavsiya:**
  - Detektorda natijani `image_callback` ichida, **kadr timestamp'i** (`msg->header.stamp`) bilan yuboring. 60 Hz qayta yuborish thread'ini olib tashlang.
  - Guidance'da timeout qo'shing:

```cpp
// detect callback
last_detect_stamp_ = rclcpp::Time(msg->header.stamp);
// control_loop
const double age = (now() - last_detect_stamp_).seconds();
if (age > detect_timeout_s_) {   // masalan 0.2 s, ROS parameter
    lost_frames_ = std::max(lost_frames_, lost_thresh_);  // TRACK_LOST ga majburan o'tish
}
```

#### [C-2] Har control tsiklida ARM va SET_MODE(Offboard) yuboriladi — pilot va PX4 failsafe'i bekor qilinadi

- **Jiddiylik:** Critical
- **Joy:**
  - `uav_vision_png/src/vision_png_control.cpp:415-416` (TAKE_OFF, 200 Hz), `:462-463` (PURSUIT, 200 Hz)
  - `uav_rl_guidance/src/rl_guidance_node.cpp:540-541`, `:568-569` (50 Hz)
  - `uav_png_pursuit/src/png_control.cpp:257-258`, `:291-292`, `:322-323`
  - `uav_vehicle_controller/.../uav_vehicle_controller.cpp:94-95`, `uav_keyboard_control/src/main.cpp:59-60`, `uav_ibvs_control/src/los_control.cpp:411-412`
- **Muammo:** `VEHICLE_CMD_COMPONENT_ARM_DISARM(1)` va `VEHICLE_CMD_DO_SET_MODE(1, 6)` sekundiga 50–200 marta yuboriladi. `offboard_active_` o'qiladi (`vision_png_control.cpp:164`), lekin hech qayerda ishlatilmaydi.
- **Nima uchun muhim:**
  - Agar PX4 failsafe'i ishga tushsa (masalan RTL/Land) yoki operator boshqa rejimga o'tsa yoki disarm qilsa, tugun **5 ms ichida** dronni qayta arm qiladi va Offboard'ga qaytaradi. Operator haqiqiy apparatda boshqaruvni qaytarib ololmaydi.
  - XRCE-DDS link'i va PX4 commander `vehicle_command` oqimi bilan to'ladi (har biriga `vehicle_command_ack` qaytadi).
- **Tavsiya:** Arming'ni alohida, chegaralangan bosqichga ajrating va `vehicle_status`'ni kuzating:

```cpp
// faqat ARMING bosqichida, 2 Hz, max N urinish
if (state_ == State::ARMING && arm_attempts_ < 10 && tick_ % 100 == 0) { arm(); set_offboard_mode(); ++arm_attempts_; }
// status callback
if (was_offboard_ && msg->nav_state != VehicleStatus::NAVIGATION_STATE_OFFBOARD) {
    RCLCPP_WARN(get_logger(), "Offboard'dan chiqildi (pilot/failsafe) — tugun boshqaruvni to'xtatadi");
    state_ = State::ABORTED;   // setpoint yuborishni to'xtatish, qayta arm QILMASLIK
}
```

### 2.2 High

#### [H-1] Geofence, minimal balandlik va umumiy tezlik chegarasi yo'q

- **Jiddiylik:** High
- **Joy:** `uav_vision_png/src/vision_png_control.cpp:486-505`; `uav_rl_guidance/src/rl_guidance_node.cpp:212-229`, `:306-313`; `uav_png_pursuit/src/png_control.cpp:207-221`
- **Muammo:**
  - Vertikal tezlik `sin(±45°)·5 + k_ey·ey(±3)` ≈ **+6.5 m/s pastga** bo'lishi mumkin. Dron 6 m balandlikda. `local_z_` bo'yicha yerga yaqinlikni hech qanday tekshiruv yo'q.
  - `vz_ey` tezlik clamp'idan **keyin** qo'shiladi, shuning uchun `|v|` ≈ 7 m/s ga yetadi va `speed_cmd` dan oshadi.
  - Gorizontal masofa (home'dan radius) cheklanmagan. Nishon yo'qolganda va C-1 holatida dron cheksiz uchadi.
- **Nima uchun muhim:** Bu yerga urilish va boshqariladigan hududdan chiqib ketish xavfi. PX4 geofence (`GF_*`) sozlanmagan, kodda ham yo'q.
- **Tavsiya:** Barcha guidance tugunlari uchun umumiy `SafetyFilter` yarating:

```cpp
Eigen::Vector3f SafetyFilter::apply(Eigen::Vector3f v, const Eigen::Vector3f& pos_ned) const {
    if (v.norm() > v_max_) v *= v_max_ / v.norm();                   // umumiy saturatsiya
    if (-pos_ned.z() < min_alt_m_)       v.z() = std::min(v.z(), 0.f);  // pastga tushishni taqiqlash
    if (-pos_ned.z() > max_alt_m_)       v.z() = std::max(v.z(), 0.f);
    Eigen::Vector2f r = pos_ned.head<2>();
    if (r.norm() > max_radius_m_ && r.dot(v.head<2>()) > 0) v.head<2>().setZero();
    return v;
}
```

Shuningdek PX4 parametrlari: `GF_ACTION`, `GF_MAX_HOR_DIST`, `GF_MAX_VER_DIST`.

#### [H-2] Detektorda `cv::Rect` uchun data race (ikki thread, mutex yo'q)

- **Jiddiylik:** High
- **Joy:** `uav_vision_dectect/src/uav_topic_subscrib.cpp:91-94` (o'qish, publish thread) va `:241`, `:251` (yozish, executor thread). E'lon: `include/uav_vision_dectect/uav_topic_subscrib.hpp:25`
- **Muammo:** `uav_result_rect` (4 ta `int`) bir thread'da yoziladi va boshqasida sinxronizatsiyasiz o'qiladi. Bu C++ standartiga ko'ra undefined behavior. Amalda "yirtilgan" (torn) rect chiqishi mumkin: masalan `x` yangi kadrdan, `width = -1` eski kadrdan.
- **Nima uchun muhim:** Bitta noto'g'ri bbox guidance'ga LOS sakrashi sifatida kiradi. PNG uni `kv·ΔLOS` ga ko'paytiradi (×4), natijada keskin manevr bo'ladi.
- **Tavsiya:** Eng sodda yo'l — C-1 dagi kabi thread'ni olib tashlab, callback ichidan publish qilish. Agar thread qolsa, `std::mutex` ishlating yoki `std::atomic<uint64_t>` ichiga paketlang.

#### [H-3] Sensor ma'lumotlarining yaroqliligi va yangiligi tekshirilmaydi

- **Jiddiylik:** High
- **Joy:** `uav_vision_png/src/vision_png_control.cpp:140-158`, `:298-306`; `uav_rl_guidance/src/rl_guidance_node.cpp:704-716`; `uav_png_pursuit/src/png_control.cpp:57-103`
- **Muammo:**
  - `roll_/pitch_/yaw_/vx_/local_z_` birinchi xabar kelguncha `0` bo'ladi. TAKE_OFF darhol `yaw = 0` bilan setpoint yuboradi.
  - `VehicleLocalPosition` dagi `xy_valid`, `z_valid`, `v_xy_valid`, `v_z_valid` hamda EKF reset counterlari e'tiborga olinmaydi.
  - Odometry/local position oqimi to'xtasa, oxirgi qiymatlar abadiy ishlatiladi. `R_b2n` eski attitude bilan hisoblanadi, LOS esa noto'g'ri NED yo'nalishga aylanadi.
  - `uav_png_pursuit`: nishon GPS oqimi to'xtasa, dron oxirgi ma'lum pozitsiyaga uchishda davom etadi.
- **Nima uchun muhim:** Noto'g'ri attitude kamera LOS'ini noto'g'ri NED yo'nalishga aylantiradi. Guidance bunday holatda to'liq tezlikda noto'g'ri tomonga uchishi mumkin.
- **Tavsiya:** Har bir kirish uchun `last_rx_time` va `valid` bayrog'ini saqlang. TAKE_OFF'dan chiqishdan oldin hammasi yangi ekanini talab qiling. PURSUIT'da ma'lumot eskirsa, `HOLD` holatiga o'ting.

```cpp
bool inputs_ok() const {
    const auto t = now();
    return (t - odom_rx_).seconds() < 0.1 && (t - lpos_rx_).seconds() < 0.1 && lpos_valid_;
}
```

#### [H-4] Failsafe siyosati yo'q: TAKE_OFF timeout'siz, TRACK_LOST/DONE cheksiz hover; batareya kuzatilmaydi; data-link failsafe o'chirilgan

- **Jiddiylik:** High
- **Joy:**
  - `uav_vision_png/src/vision_png_control.cpp:412-438` (hover thrust kelmasa abadiy TAKE_OFF), `:528-540` (TRACK_LOST — abadiy aylanish), `:546-551` (DONE — abadiy hover)
  - `uav_rl_guidance/src/rl_guidance_node.cpp:538-595` (xuddi shunday)
  - `run_swarm.sh:165-167` (`NAV_DLL_ACT 0`)
  - Butun repo: `BatteryStatus` obunasi yo'q
- **Muammo:** Hech bir tugunda "missiya tugadi yoki muvaffaqiyatsiz bo'ldi → Land/RTL" o'tishi yo'q. Batareya darajasi kuzatilmaydi. Data-link loss failsafe ataylab o'chirilgan. Bu SITL uchun tushunarli, lekin skriptda "faqat SITL" degan himoya yo'q.
- **Nima uchun muhim:** Real apparatda batareya tugaguncha yoki odam aralashguncha dron havoda aylanib turadi. Barcha himoya PX4 default'lariga bog'liq bo'lib qoladi.
- **Tavsiya:**
  - `takeoff_timeout_s`, `lost_timeout_s` va `done_hold_s` parametrlarini qo'shing. Ular tugagach `VEHICLE_CMD_NAV_LAND` yoki `NAV_RETURN_TO_LAUNCH` yuboring va boshqaruvni PX4'ga qaytaring.
  - `/fmu/out/battery_status` ga obuna bo'ling: `remaining < 0.25` bo'lsa ABORT holatiga o'ting.
  - `run_swarm.sh` da `NAV_DLL_ACT=0` yoniga ogohlantirish qo'ying va `PX4_SIM_MODEL` bo'lmasa skriptni to'xtating.

#### [H-5] LightTrack nishonni yo'qotganini confidence bo'yicha emas, argmax indeksining "sakrashi" bo'yicha aniqlaydi

- **Jiddiylik:** High
- **Joy:** `uav_vision_dectect/src/LightTrack.cpp:177-189`; ishlatilishi `uav_topic_subscrib.cpp:222`
- **Muammo:**
  - `target_pos_change()` 18×18 score map'ning **flatten qilingan** indeksidagi farqni `<= 25` bilan solishtiradi. Bir qatorga siljish = 18 ta indeks, ikki qatorga siljish = 36 ta indeks. Demak vertikal harakat "yo'qotish" deb, katta gorizontal sakrash esa "normal" deb hisoblanishi mumkin.
  - `last_cls_score_positon` — **global `static`** o'zgaruvchi (barcha instance'lar uchun umumiy) va magic `170` ga reset qilinadi.
  - `track_score` hisoblanadi (`:225`), lekin yo'qotishni aniqlashda ishlatilmaydi.
- **Nima uchun muhim:** Tracker fonga (daraxt, bulut) "yopishib" qolsa ham "Tracking" holati davom etadi. Guidance noto'g'ri nishon ortidan to'liq tezlikda uchadi.
- **Tavsiya:** Yo'qotishni `track_score < score_thresh` (ROS parameter) va 2D masofa (`hypot(dr, dc)`) bo'yicha aniqlang. Holatni class a'zosiga o'tkazing. Har N kadrda YOLO bilan qayta tasdiqlang (re-detection).

#### [H-6] Bir xil parametr uchun ikki xil default: `.hpp` va `params.yaml` farq qiladi — `ros2 run` va `ros2 launch` boshqacha uchadi

- **Jiddiylik:** High
- **Joy:** `uav_vision_png/include/uav_vision_png/vision_png_control.hpp:184-185, 222, 230, 239` va `uav_vision_png/config/params.yaml:21, 28, 35, 43-45`
- **Muammo:**

| Parametr | `.hpp` (ros2 run) | `params.yaml` (ros2 launch) |
| :--- | :--- | :--- |
| `k_ey` | 0.0056 | **0.012** (2.1×) |
| `k1_yaw` | 0.0008 | 0.0005 |
| `d_gain` | 2.0 | 1.0 |
| `coast_thresh` / `lost_thresh` | 15 / 45 | 30 / 90 |

  `README.zh-CN.md:172-173` esa `ros2 run` ni "tavsiya etilgan" usul deb ko'rsatadi.
- **Nima uchun muhim:** Ishga tushirish usuliga qarab vertikal gain ikki baravar farq qiladi. Natijalarni takrorlab bo'lmaydi, tuning esa chalg'ituvchi.
- **Tavsiya:** Default'larni bitta joyda saqlang. `params.yaml` ni yagona manba qiling va kodda `declare_parameter` uchun default'siz (yoki aynan bir xil) qiymat bering. Shuningdek `uav_rl_guidance` defaultlarini `params.yaml` bilan sinxron qiluvchi test qo'shing.

#### [H-7] `bench_test:=true` dronni arm qiladi va uchiradi

- **Jiddiylik:** High
- **Joy:** `uav_rl_guidance/src/rl_guidance_node.cpp:497-501`, `:565-580`; `uav_rl_guidance/launch/rl_guidance.launch.py:23-24`
- **Muammo:** "Bench test" faqat TAKE_OFF'ni o'tkazib yuboradi. Birinchi detection kelishi bilan PURSUIT boshlanadi: `arm()`, `set_offboard_mode()` va velocity setpoint'lar yuboriladi, ya'ni dron **yerdan** to'g'ridan-to'g'ri 2–5 m/s buyruq bilan harakatlanadi.
- **Nima uchun muhim:** Stolda (bench) propellerlar o'rnatilgan holda sinash odamga jarohat yetkazishi mumkin. Nomi xavfsiz ko'rinadi, lekin aslida bunday emas.
- **Tavsiya:** `bench_test` rejimida `arm()`/`set_offboard_mode()`/`traj_pub_` ni butunlay o'chiring va faqat `/vpng_data` hamda log chiqaring ("dry-run").

#### [H-8] `uav_vehicle_controller`: join qilinmagan thread'lar (`std::terminate`), data race, chiqishda oxirgi tezlik abadiy yuboriladi

- **Jiddiylik:** High
- **Joy:** `uav_vehicle_controller/include/uav_vehicle_controller/uav_vehicle_controller.cpp:78-79`, `:86-100`, `:170-241` (`'x'` → `:230-232`); `.hpp:38-39`
- **Muammo:**
  - `std::thread` a'zolari destructorda join qilinmaydi. Node yo'q qilinganda `std::terminate()` chaqiriladi (crash).
  - `keyboard_msg` bir thread'da yoziladi, boshqasida publish qilinadi (data race). `uav_current_yaw` initsializatsiya qilinmagan.
  - `'x'` bosilganda faqat klaviatura thread'i chiqadi, control thread esa oxirgi tezlikni **30 Hz da abadiy** yuborishda davom etadi.
  - Tezlik `±0.05` qadam bilan cheksiz to'planadi.
- **Nima uchun muhim:** "Exit" tugmasi dronni to'xtatmaydi. Dron oxirgi buyruq bo'yicha cheksiz uchadi.
- **Tavsiya:** Paketni o'chiring (`COLCON_IGNORE`) yoki: `std::atomic<bool> stop_` qo'shing, destructorda join qiling, `'x'` da nol tezlik + LAND yuboring, tezlikni `[-v_max, v_max]` ga clamp qiling va mutex qo'shing.

#### [H-9] `uav_keyboard_control`: constructor ichida cheksiz sikl, 10 µs busy-loop, Q/E yo'nalishlari teskari

- **Jiddiylik:** High
- **Joy:** `uav_keyboard_control/src/main.cpp:50` (`run()` constructor ichida), `:63` (`sleep_for(10µs)`, izohda "100ms" deyilgan), `:145-159`
- **Muammo:**
  1. `run()` bloklovchi sikl bo'lib, constructordan chaqiriladi. Natijada `rclcpp::spin()` ga hech qachon yetib bo'lmaydi va `status_callback` ishlamaydi.
  2. Control thread 10 µs da bir marta 4 ta xabar yuboradi (~400 000 msg/s), bu esa DDS/XRCE link'ni to'ldiradi.
  3. `'q'` ("Moving Up") NED `z` ni **oshiradi**, bu esa **pastga tushish** demakdir. `'e'` ("Down") esa ko'taradi.
- **Nima uchun muhim:** Operator "yuqoriga" bosganda dron yerga qarab tushadi. Pozitsiya chegarasi ham yo'q (`z > 0`, ya'ni yer ostiga buyruq berish mumkin).
- **Tavsiya:** Paketni o'chiring yoki tuzating: `'q'` → `position[2] -= 0.1`, `z` ni `[-max_alt, -min_alt]` ga clamp qiling, `run()` ni alohida thread'ga ko'chiring va 10 Hz timer ishlating.

### 2.3 Medium

#### [M-1] `N_png` parametri hech narsaga ta'sir qilmaydi

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_png/include/.../vision_png_control.hpp:220`; `src/vision_png_control.cpp:50, 67`; `launch/vision_png.launch.py:28-30, 47`; `config/params.yaml:13`
- **Muammo:** `N_png_` o'qiladi va log'ga chiqariladi (`:230`), lekin formulada `kv_`/`kz_` ishlatiladi (`:350-351`). Launch fayl esa `N_png` ni "navigatsiya gain'i" sifatida taklif qiladi.
- **Nima uchun muhim:** Foydalanuvchi `N_png:=3.0` bilan tuning qiladi, lekin hech narsa o'zgarmaydi. Bu esa noto'g'ri ilmiy xulosaga olib keladi.
- **Tavsiya:** `N_png` ni olib tashlang yoki `kv_ = kz_ = N_png_` qiling (bu xatti-harakat o'zgarishi bo'ladi, shuning uchun alohida qaror kerak).

#### [M-2] Coast va TRACK_LOST oralig'ida eskirgan burchaklar bilan to'liq PNG; RL fallback esa keskin to'xtaydi

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_png/src/vision_png_control.cpp:466-505`; `uav_rl_guidance/src/rl_guidance_node.cpp:244-253`, `:606-614`
- **Muammo:**
  - `vision_png`: `coast_thresh <= lost_frames < lost_thresh` oralig'ida kod oddiy PNG yo'liga tushadi. Lekin `png_calculate()` yangilanmaydi (`:283`), shu sabab eski `d_v_angle_*` va **eski `ey_`** bilan vertikal kompensatsiya qo'llanadi.
  - `rl` (`fallback_png`): `png_step(nullopt)` `v = 0` qaytaradi, natijada dron 5 m/s dan birdaniga 0 ga tushadi.
  - Ikki tugun "bir xil state machine" deb hujjatlangan, lekin bu holatda boshqacha ishlaydi.
- **Tavsiya:** Uch bosqichni aniq ajrating: `COAST` (oxirgi buyruq, cheklangan vaqt), `DECELERATE` (tezlikni rampa bilan kamaytirish), `HOLD`/`SEARCH`. Ikkala tugunda bir xil kutubxona kodini ishlating (M-17).

#### [M-3] RL watchdog'ning "tezlik > 1.5×speed_cmd" sharti hech qachon bajarilmaydi

- **Jiddiylik:** Medium
- **Joy:** `uav_rl_guidance/src/rl_guidance_node.cpp:638-642` va `:222`; `uav_rl_guidance/README.md:108-112`
- **Muammo:** `decode_action` tezlikni `[speed_min, speed_cmd]` oralig'ida chiqaradi, shuning uchun `speed > 1.5·speed_cmd` hech qachon true bo'lmaydi. Watchdog amalda faqat NaN/Inf va ONNX exception'larini ushlaydi. Policy'ning noto'g'ri, lekin chekli buyruqlari (masalan nishondan uzoqlashish) aniqlanmaydi. README ham "hidden state saqlanadi" deydi (`:112`), lekin kod uni reset qiladi (`:653`).
- **Tavsiya:** Semantik tekshiruvlar qo'shing: buyruq yo'nalishi bilan LOS orasidagi burchak `> X°` bo'lsa, `vz` balandlik chegarasiga zid bo'lsa yoki masofa proxy'si (`log_w`) N tick davomida kamaysa, fallback'ga o'ting. README'ni ham kodga moslang.

#### [M-4] `policy_meta.json` yuklanmaydi — model va decode parametrlari mos kelmasligi mumkin

- **Jiddiylik:** Medium
- **Joy:** `uav_rl_guidance/include/.../rl_guidance_node.hpp:256-257` (izoh "policy_meta.json dan yuklanadi" deydi); `models/policy_meta.json`
- **Muammo:** Kodda JSON o'qilmaydi. `dv_angle_max`, `speed_min`, `elev_clamp`, `obs_dim`, kamera parametrlari qattiq yozilgan. `feature_version` tekshirilmaydi.
- **Nima uchun muhim:** Yangi model boshqa normalizatsiya bilan eksport qilinsa, tugun xato bermaydi va noto'g'ri obs/action bilan uchadi.
- **Tavsiya:** Ishga tushganda meta faylni o'qing va `obs_dim == 15`, `act_dim == 4`, `feature_version == 1` hamda kamera parametrlari ROS parametrlari bilan mos kelishini tekshiring. Mos kelmasa, `fallback_png = true` qiling va ERROR chiqaring.

#### [M-5] Policy dt qattiq `0.05`, real timer jitter hisobga olinmaydi; detection 60 Hz, policy 20 Hz

- **Jiddiylik:** Medium
- **Joy:** `uav_rl_guidance/src/rl_guidance_node.cpp:492-494`, `:626-627`; `build_features` `:172-174`
- **Muammo:** LOS rate `Δ/0.05` bilan hisoblanadi. Wall timer kechiksa (CPU yuklamasi, ONNX), haqiqiy dt boshqacha bo'ladi va policy'ga noto'g'ri rate kiradi. Detection esa 20 Hz emas, oxirgi qiymat sifatida olinadi, ya'ni o'qitish va inference sharoitlari farq qilishi mumkin.
- **Tavsiya:** dt ni `now() - last_tick_` dan hisoblang va `[0.03, 0.1]` ga clamp qiling. Detection timestamp'ini feature'ga kiriting.

#### [M-6] `uav_png_pursuit`: balandlik manbalari aralashgan (barometr va GPS)

- **Jiddiylik:** Medium
- **Joy:** `uav_png_pursuit/src/png_control.cpp:94` (`local_z_` = EKF/baro), `:73` va `:218` (`self_pos_` = GPS MSL), `:309`
- **Muammo:** TAKE_OFF tugashi `local_z_` bo'yicha, PURSUIT'dagi vertikal boshqaruv esa GPS balandligi farqi bo'yicha aniqlanadi. GPS balandlik shovqini (SITL'da ham bor) `alt_err·2` orqali to'g'ridan-to'g'ri `vz` ga kiradi.
- **Tavsiya:** O'z pozitsiyasi uchun `VehicleLocalPosition` dan foydalaning. Nishon uchun esa umumiy reference (`ref_lat/ref_lon`) orqali local frame'ga o'tkazing.

#### [M-7] "Contact" aniqlash nishon GPS'iga bog'liq va state'ni DONE ga o'tkazadi — "GPS faqat statistika uchun" degan da'vo noto'g'ri

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_png/src/vision_png_control.cpp:592-599`; `uav_rl_guidance/src/rl_guidance_node.cpp:883-889`; `uav_vision_png/package.xml:11`
- **Muammo:** Guidance tugashi (`state_ = DONE`) oracle ma'lumotga (nishon GPS) bog'liq. Real apparatda nishon GPS'i bo'lmaydi va missiya hech qachon tugamaydi. Shuningdek `save_stats_to_csv` faqat PURSUIT'ning coast bo'lmagan yo'lida chaqiriladi (`:517`), shuning uchun coast paytida hit qayd etilmaydi.
- **Tavsiya:** Terminatsiyani vizual mezonlar bilan aniqlang (bbox o'lchami yoki `log_w` chegarasi, nishonning kadrdan "portlab" chiqishi). GPS orqali contact faqat **log** bo'lsin, holatga ta'sir qilmasin. Bu xatti-harakat o'zgarishi, alohida qaror talab qiladi.

#### [M-8] Sinusoidal nishon "tebranish" o'rniga doimiy yon tomonga suriladi

- **Jiddiylik:** Medium
- **Joy:** `uav_target_sim/src/uav_target_sim.cpp:177-186`
- **Muammo:** `a_y = A·sin(ωt)` integrallanganda `v_y = (A/ω)(1 − cos ωt)` hosil bo'ladi, ya'ni o'rtacha **1 m/s** doimiy yon tezlik. Nishon chegaraga borib, boundary kuchi bilan qaytariladi. README esa buni "periodic evasion" deb ta'riflaydi.
- **Nima uchun muhim:** "sinusoidal" bo'yicha statistika aslida boshqa manevr uchun olingan.
- **Tavsiya:** `vel_y_ = (A/ω)·(−cos ωt)` (nol o'rtacha) yoki `vel_y_` ni `-A/ω` dan boshlang. Bu simulyatsiya xatti-harakatini o'zgartiradi, shuning uchun alohida qaror kerak.

#### [M-9] Nishon simulyatori ARM/OFFBOARD'ni faqat bir marta yuboradi

- **Jiddiylik:** Medium
- **Joy:** `uav_target_sim/src/uav_target_sim.cpp:85-94`
- **Muammo:** 1.5 s dan keyin bitta urinish qilinadi. Agar PX4 hali tayyor bo'lmasa (EKF, GPS fix), nishon hech qachon ko'tarilmaydi va xato ham chiqmaydi.
- **Tavsiya:** `vehicle_status` ga obuna bo'ling va armed + offboard bo'lguncha 1 Hz da qayta urining (maksimal N marta). Muvaffaqiyatsiz bo'lsa ERROR chiqaring.

#### [M-10] LightTrack: `lr` va `lr_` aralashtirilgan; float bilan indeks hisoblash; `fast_exp` UB

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_dectect/src/LightTrack.cpp:290-301`, `:266-273`, `:7-14`
- **Muammo:**
  1. `res_w = pred_w * lr + (1 - lr_) * target_sz.x`. Original LightTrack/SiamFC++ formulasi `pred_w*lr_ + (1-lr_)*sz`. Bundan tashqari `:300-301` da yana smoothing qilinadi, ya'ni o'lcham ikki marta filtrlanadi.
  2. `c_max = ((float)i / rows - r_max) * rows`: float yaxlitlash xatosi ±1 ustun xatoga olib keladi. To'g'risi `i % cols`.
  3. `fast_exp`: `|x| > ~88` bo'lganda `(1<<23)*(...)` `uint32_t` diapazonidan chiqadi. Float→unsigned konversiyasi undefined behavior. Sigmoid juda katta manfiy logit'larda noto'g'ri qiymat qaytarishi mumkin.
- **Tavsiya:** `std::exp` ishlating (324 element — tezlik farqi sezilmaydi). `r_max = i / cols; c_max = i % cols;` qiling. LightTrack upstream formulasini qayta tekshiring.

#### [M-11] Detektor ishga tushishdagi xatolar: YOLO yuklanmasa jim ishlayveradi; LightTrack exception'i ushlanmaydi

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_dectect/src/uav_topic_subscrib.cpp:23-29`, `:59`, `:147`
- **Muammo:** `YoloDetector` yaratilmasa, faqat ERROR log chiqadi va tugun abadiy `-1` yuborib turadi (tashqaridan "nishon yo'q" holatidan farqlab bo'lmaydi). `new LightTrack(...)` exception tashlasa (model topilmasa), process qulaydi. `initTensorRT` nomi ham noto'g'ri: TensorRT emas, ONNX Runtime ishlatiladi.
- **Tavsiya:** Model yuklanmasa, tugundan xato bilan chiqing (`throw` yoki `rclcpp::shutdown()`). Sog'liq holatini `diagnostic_msgs` orqali e'lon qiling. Raw pointer o'rniga `std::unique_ptr<LightTrack>` ishlating.

#### [M-12] Detection threshold va tracking rejimi qattiq yozilgan, izohi esa noto'g'ri

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_dectect/src/uav_topic_subscrib.cpp:132`, `:169`, `:18-21`
- **Muammo:** `best_score > 0.8` (izohda "0.3" deyilgan). `enable_tracking = true` (izohda "ROS Param bo'lishi kerak" deyilgan). `confThreshold` 0.4 ham qattiq yozilgan.
- **Tavsiya:** `declare_parameter("det_score_thresh", 0.8)`, `declare_parameter("enable_tracking", true)` qo'shing va izohlarni tuzating.

#### [M-13] `uav_ibvs_control` (deprecated) build qilinadi, lekin unda UB va xavfli mantiq bor

- **Jiddiylik:** Medium (paket "deprecated", lekin install bo'ladi va `ros2 run` bilan ishga tushirish mumkin)
- **Joy:** `uav_ibvs_control/include/los_control.hpp:254` va `src/los_control.cpp:407, 418` (`offboard_setpoint_counter_` initsializatsiya qilinmagan); `src/los_control.cpp:68` (detection TAKE_OFF paytida ham state'ni `tracking` ga o'tkazadi); `:362` (`acos` argumenti clamp qilinmagan, natijada NaN); `:330, 353, 378` (tezlik farqi tezlanish sifatida ishlatiladi; `d_a − m·g` birliklari aralash); `include/los_control.hpp:279-288` (`VehicleRatesSetpoint.timestamp` qo'yilmagan); `src/kalman.cpp:17-26` (sintaktik noto'g'ri, build'ga kirmaydi); `src/params.yaml` (`uav_chase` namespace — hech qachon yuklanmaydi).
- **Nima uchun muhim:** Bitta `ros2 run uav_ibvs_control uav_ibvs_control` buyrug'i hover thrust aniqlanmasdan va balandlikka yetmasdan body-rate rejimida pursuit'ni boshlashi mumkin. NaN rate'lar ham chiqishi mumkin.
- **Tavsiya:** `uav_ibvs_control/COLCON_IGNORE` qo'shing yoki paketni `archive/` ga ko'chiring. Agar saqlansa: `int offboard_setpoint_counter_ = 0;`, `acos(std::clamp(dot, -1.0, 1.0))`, state o'tishini faqat `image_detect` holatidan ruxsat bering.

#### [M-14] BC recorder: RGB/BGR almashib ketgan, `step` e'tiborga olinmaydi, FPS qattiq yozilgan

- **Jiddiylik:** Medium (o'quv ma'lumotlari buziladi)
- **Joy:** `uav_bc_recorder/uav_bc_recorder/recorder_node.py:53-56`, `:250`, `:279`
- **Muammo:** Gazebo bridge odatda `rgb8` yuboradi. `imgmsg_to_numpy` encoding'ni konvertatsiya qilmaydi va `VideoWriter` uni BGR deb yozadi, natijada qizil va ko'k kanallar almashadi. Detektor esa `cv_bridge ... BGR8` orqali to'g'ri rangni ko'radi, ya'ni dataset va inference ranglari mos emas. `msg.step` padding hisobga olinmaydi. Video 30 FPS deb yoziladi, haqiqiy kadr chastotasi esa boshqa bo'lishi mumkin.
- **Tavsiya:**

```python
arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * c].reshape(msg.height, msg.width, c)
if msg.encoding == "rgb8":
    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
```

  Har kadrning timestamp'ini CSV'ga yozing.

#### [M-15] Xavfsizlik: DDS/XRCE link autentifikatsiyasiz

- **Jiddiylik:** Medium (SITL uchun Low, real apparat uchun High)
- **Joy:** `run_swarm.sh:107` (`MicroXRCEAgent udp4 -p 8888`); butun loyiha bo'ylab default DDS domain
- **Muammo:** Bir tarmoqdagi istalgan kishi `/px4_1/fmu/in/vehicle_command` ga ARM/DISARM yoki `trajectory_setpoint` yuborishi mumkin. SROS2 yo'q va `ROS_LOCALHOST_ONLY` o'rnatilmagan.
- **Tavsiya:** Real apparatda XRCE'ni serial/UART orqali ulang. ROS tomonida SROS2 (enclaves, access control) yoki kamida `ROS_DOMAIN_ID` + `ROS_LOCALHOST_ONLY=1` dan foydalaning. Docker'da `network_mode` ni ham ko'rib chiqing.

#### [M-16] Qattiq yozilgan MAVLink ID va topic prefikslari

- **Jiddiylik:** Medium
- **Joy:** `target_system = 2` — `vision_png_control.cpp:680`, `rl_guidance_node.cpp:830`, `png_control.cpp:415`, `uav_control.cpp:114`, `uav_vehicle_controller.cpp:131`, `uav_keyboard_control/src/main.cpp:95`, `los_control.hpp:411`; `target_system = 3` — `uav_target_sim.cpp:230`; `/px4_1/...`, `/px4_2/...` ham hamma joyda qattiq yozilgan.
- **Muammo:** Boshqa instance yoki real apparatga (odatda `MAV_SYS_ID = 1`) o'tishda kodni 8 ta joyda o'zgartirish kerak. Noto'g'ri `target_system` bilan PX4 buyruqni e'tiborsiz qoldiradi.
- **Tavsiya:** `declare_parameter("target_system", 2)` qo'shing va ROS namespace + relative topic ishlating (`fmu/in/...`, launch'da esa `namespace='px4_1'`).

#### [M-17] Kod takrorlanishi: state machine, PX4 helperlar, CSV va quaternion konversiyasi

- **Jiddiylik:** Medium
- **Joy:** `default_log_path` 4 nusxada (`vision_png_control.cpp:30`, `rl_guidance_node.cpp:20`, `png_control.cpp:27`, `los_control.cpp:10`); quaternion→Euler 6 nusxada; `publish_vehicle_command`/`publish_offboard_*` 7 nusxada; `vision_png` va `rl` state machine'lari deyarli bir xil.
- **Muammo:** Bir joydagi tuzatish boshqasiga o'tmaydi. Masalan `rl` pitch uchun `asin` argumentini clamp qiladi (`rl_guidance_node.cpp:69-71`), `vision_png` esa yo'q (`vision_png_control.cpp:146`).
- **Tavsiya:** `uav_common` C++ kutubxonasini yarating: `Px4OffboardInterface` (arming, heartbeat, setpoint), `SafetyFilter` (H-1), `geometry.hpp` (`quat_to_euler`, `pixel_to_los`, `wrap_pi`), `CsvLogger`. Guidance tugunlari faqat guidance qonunini o'z ichiga olsin.

#### [M-18] `uav_vehicle_controller` build katalogiga nisbiy include yo'li bilan murojaat qiladi

- **Jiddiylik:** Medium
- **Joy:** `uav_vehicle_controller/include/uav_vehicle_controller/uav_vehicle_controller.hpp:14`
- **Muammo:** `#include "../../../../build/px4_msgs/rosidl_generator_cpp/..."` faqat `ws/src/<pkg>` tuzilmasida va default `build/` nomida ishlaydi. `--build-base` o'zgarsa yoki paket boshqa joyda bo'lsa, build buziladi. Bu include ortiqcha ham, chunki `px4_msgs/msg/vehicle_odometry.hpp` allaqachon ulangan.
- **Tavsiya:** Bu qatorni o'chiring.

#### [M-19] Model fayllari git'da (≈94 MB), LFS ishlatilmagan; bitta model umuman ishlatilmaydi

- **Jiddiylik:** Medium
- **Joy:** `uav_vision_dectect/model/` (94 MB): `GDUT_UAV.onnx` + `.onnx.data`, `drone_v1200.onnx` (kodda murojaat yo'q); `uav_rl_guidance/models/policy.pt`; `policy_meta.json:18` (muallifning lokal absolut yo'li)
- **Tavsiya:** Git LFS yoki release asset'lardan foydalaning. Ishlatilmaydigan modelni olib tashlang. Har bir model uchun sha256 va o'qitish manbasini hujjatlashtiring.

#### [M-20] Analiz skriptlari balandlikni ikki marta teskari qiladi

- **Jiddiylik:** Medium (natijalar grafiklari noto'g'ri)
- **Joy:** `assets/vpng_plot.py:54-55`; `assets/vpng_plot.m:50-57`; yozuvchi tomoni `uav_vision_png/src/vision_png_control.cpp:611-612` (CSV'ga allaqachon `-z`, ya'ni **Up** yoziladi)
- **Muammo:** CSV'dagi `self_z`/`target_z` allaqachon "yuqori musbat" ko'rinishida. Skript yana `-self_z` qiladi, shuning uchun 3D grafikda dronlar yer ostida ko'rinadi. `vpng_plot.m:9` mavjud bo'lmagan `vpng_pursuit_stats.csv` faylini kutadi (repoda faqat `_circle/_sinusoidal/_random_walk` bor).
- **Tavsiya:** Skriptlarda `plot_self_u = self_z` qiling. CSV ustunlarini `self_up` deb qayta nomlang (CSV formati o'zgaradi, shuning uchun alohida qaror kerak). Fayl nomini argument sifatida qabul qiling.

#### [M-21] Build reproducibility: `latest` release, qattiq yozilgan `/usr/local`, ortiqcha `OpenMP REQUIRED`

- **Jiddiylik:** Medium
- **Joy:** `scripts/setup_env.sh:87-88` (`ros-apt-source` `releases/latest`); `uav_vision_dectect/CMakeLists.txt:29` (`find_package(OpenMP REQUIRED)`, lekin kodda `#pragma omp` yo'q); `:35-38` va `uav_rl_guidance/CMakeLists.txt:25-26` (ORT faqat `/usr/local` dan qidiriladi); `px4_ros_com` submoduli release tag emas, `beta-384-g86e9aeb` ga pin qilingan
- **Tavsiya:** `ros-apt-source` versiyasini pin qiling. `OpenMP` ni olib tashlang. ORT uchun `find_package(onnxruntime CONFIG)` yoki `ONNXRUNTIME_ROOT` cache o'zgaruvchisidan foydalaning. Docker base image'ni digest bilan pin qiling.

### 2.4 Low

| ID | Joy | Muammo | Tavsiya |
| :--- | :--- | :--- | :--- |
| L-1 | `vision_png_control.cpp:224-227` (va `.hpp:103-104, 136`) | Izoh "20 Hz", timer esa 25 ms = **40 Hz** | Izohni tuzating yoki timer'ni 50 ms qiling |
| L-2 | `png_control.cpp:116-118`, `png_control.hpp:103` | Izoh "50Hz"/"20Hz", timer 30 ms ≈ 33 Hz; `dt_` ishlatilmaydi | Bitta parametr: `control_rate_hz` |
| L-3 | `los_control.cpp:154-165` | "20Hz" → 20 ms (50 Hz), "5Hz" → 5 ms (200 Hz) | Izohlarni tuzating |
| L-4 | `vision_png_control.cpp:316`, `rl_guidance_node.cpp:94`, `png_control.cpp:13-15, 128, 152` | `atan2(N, E)` izohda "North = 0, soat yo'nalishida" deb yozilgan, aslida **East = 0, soat yo'nalishiga teskari**. `vx = sin, vy = cos` bilan ichki jihatdan izchil, lekin `/vpng_data` dagi `los_angle_z` PX4 yaw konvensiyasidan farq qiladi | Izohni tuzating. Kelajakda `atan2(E, N)` ga o'tish mumkin (xatti-harakat o'zgarishi, alohida qaror kerak) |
| L-5 | `vision_png_control.cpp:283, 404-405` | `lost_frames_total` doim 0 (funksiya `detect_w == -1` da avvalroq qaytadi) | Hisoblagichni detect callback'ga ko'chiring |
| L-6 | `vision_png_control.cpp:391-392` | `diff_los_angle_*` `last_*` yangilangandan keyin hisoblanadi, shuning uchun doim ≈ 0 | Avval hisoblangan `diff_LOS_*` ni yuboring |
| L-7 | `vision_png_control.cpp:602-607` | Izoh "har 10 kadrda", kod `% 2`; funksiya 200 Hz control loop'dan chaqiriladi (100 Hz CSV); `static int csv_counter` funksiya ichida | Izoh/chastotani tuzating, hisoblagichni class a'zosiga aylantiring |
| L-8 | `vision_png_control.cpp:485-493` | PURSUIT'ning birinchi tick'larida (PNG init'dan oldin) `d_v_angle = 0`, natijada ≤ 25 ms davomida Sharqqa 2 m/s buyruq ketadi | PNG init bo'lmaguncha nol tezlik yuboring |
| L-9 | `vision_png_control.cpp:146` va boshqalar | `asin` argumenti `[-1, 1]` ga clamp qilinmagan (normallashmagan quaternion → NaN) | `std::clamp` (M-17 bilan birga) |
| L-10 | `vision_png_control.cpp:134-136, 259-262`; `los_control.cpp:71-72` | `system_clock` ishlatiladi; `use_sim_time` bilan nomuvofiq | `this->now()` dan foydalaning |
| L-11 | `vision_png_control.cpp:363-368`; `png_control.cpp:339-344`; `LightTrack.cpp:226-227`; `los_control.cpp:86, 140-142`; `uav_vehicle_controller.cpp:119` | INFO/`cout` 30–200 Hz da chiqadi: log'ni to'ldiradi va CPU vaqtini oladi | `RCLCPP_DEBUG` yoki `*_THROTTLE` |
| L-12 | `yolo_detector.cpp:100-106`; `LightTrack.cpp:101-118, 238-257`; `uav_topic_subscrib.cpp:124` | Hot loop'da har kadr uchun vector/Mat allocation | Buferlarni a'zo sifatida bir marta ajrating |
| L-13 | `LightTrack.cpp:314`; `LightTrack.h:57-58` | `track()` `init()` dagi kadr o'lchamini ishlatadi. O'lcham o'zgarsa, buffer overrun bo'ladi | `track(const cv::Mat&)` qabul qiling va o'lchamni tekshiring |
| L-14 | `run_swarm.sh:107-108, 122-123, 158-159, 198` | `$!` — pipeline'dagi `rotatelogs` PID'i, `px4` emas: `wait`/`kill` noto'g'ri jarayonga ta'sir qiladi (oxirida `killall -9` vaziyatni qutqaradi) | `px4 ... > >(rotatelogs ...) &` yoki `pgrep` |
| L-15 | `run_swarm.sh:156` va `:185` | Pose `"20,0"`, xulosada esa "(0, 20)" | Matnni tuzating |
| L-16 | `run_swarm.sh:131-150` | Tab bilan noto'g'ri indent; `/tmp/camera_bridge.yaml` qat'iy yo'l | `mktemp` va bir xil indent |
| L-17 | `launch_bc_collection.sh:15, 33-45, 138` | `trap` faqat oxirida o'rnatiladi; `wait_until` xato bersa, sim jarayonlari tirik qoladi | `trap` ni boshida o'rnating |
| L-18 | `recorder_node.py:392-406` | SIGINT'da `destroy_node`/`rclpy.shutdown` ikki marta chaqiriladi | Custom signal handler'ni olib tashlang |
| L-19 | `uav_target_sim.cpp:57-63, 239-246`; `.hpp:55-56, 62, 90` | Ishlatilmaydigan subscription'lar, `enu_xyz`, `angular_speed_` default'i (0.0025 → 0.05 ga yoziladi) | Tozalang |
| L-20 | `uav_vision_dectect/src/uav_control.cpp` + `main.cpp:21, 26` | Izohga olingan, lekin build qilinadigan avto-arm tuguni (`target_system = 2`, `(5, 5, -5)` ga uchadi) | Olib tashlang |
| L-21 | `uav_topic_subscrib.hpp:24, 49-50`; `rl_guidance_node.hpp:210, 260`; `rl_guidance_node.cpp:33`; `uav_vehicle_controller.cpp:19-30`; `timer.h` | Ishlatilmaydigan a'zolar/funksiyalar (`uav_camera_frame`, `ort_session_opts_`, `kMPerDegLat*`, `getKey`) | Tozalang |
| L-22 | `rl_guidance_node.cpp:731-738` va `CMakeLists.txt:21, 41` | GeographicLib link qilingan, lekin flat-earth formulasi ishlatiladi; `vision_png` esa `LocalCartesian` ishlatadi, ya'ni statistika mos emas | Bitta usulni tanlang |
| L-23 | `rl_guidance_node.cpp:142, 905` | `<cstring>`/`<iomanip>` include qilinmagan (tranzitiv include'ga tayanadi) | Aniq include qo'shing |
| L-24 | `rl_guidance_node.cpp:910` | CSV'dagi `d_v_angle_*` ustunlari doim `0,0`, "bir xil format" da'vosiga zid | Haqiqiy qiymatlarni yozing |
| L-25 | `png_control.cpp:145-147` | `r < 0.3` tarmog'i hech qachon ishlamaydi (`reach_radius = 0.5` avval tekshiriladi); `r = 0` da `normalized()` NaN beradi | Olib tashlang |
| L-26 | `png_control.cpp:424-441` | CSV INIT'dan boshlab har tick yoziladi, `is_open` va flush tekshirilmaydi; izohda "ENU" deyilgan, aslida NED/Up | Tuzating |
| L-27 | `uav_vehicle_controller.cpp:204-216` | `'a'` ("Left") yaw'ni oshiradi, NED'da bu **o'ngga** burilish | Belgini almashtiring |
| L-28 | Nomlar: `uav_vision_dectect`, `uav_topic_subscrib`, `detcte_loss`, `tracke_msg_flag`, `last_cls_score_positon`, `IsChangeFlag`, `uav_chase` (class nomi) | Imlo xatolari va noizchil uslub | Alohida refactoring PR (paket nomini o'zgartirish launch/README/skriptlarga ta'sir qiladi) |
| L-29 | `package.xml` (8 ta paket) | `TODO: License declaration`, `TODO: Package description` | Litsenziyani belgilang (root'da `LICENSE` yo'q) |
| L-30 | `ros2_helloworld/`, `uav_keyboard_control/include/.../DroneKeyboardControl.h` | Keraksiz demo paket, bo'sh header | Olib tashlang |
| L-31 | `uav_topic_subscrib.cpp:269-272` | `imshow`/`waitKey` executor callback ichida (GUI bloklanishi kadrlarni kechiktiradi) | `headless` default'ini `true` qiling yoki GUI'ni alohida thread'ga ko'chiring |
| L-32 | `uav_bringup/launch/bringup.launch.py:61-67` | `guidance:=gps_png` da ham detektor ishga tushadi (ortiqcha GPU/CPU) | `condition=UnlessCondition(...)` |
| L-33 | `uav_target_sim/launch/target_sim.launch.py` | `max_range` argumenti e'lon qilinmagan (faqat `bringup` uzatadi) | `DeclareLaunchArgument('max_range')` |

---

## 3. Bo'limlar bo'yicha xulosa

### 3.1 Arxitektura va dizayn

- **Yaxshi:** Perception → guidance → PX4 qatlamlari aniq ajratilgan, topic interfeysi oddiy (`RectMsg`). Guidance algoritmlari bir-birini almashtira oladi (`bringup guidance:=...`), launch orqali parametrlash mumkin.
- **Kamchiliklar:** Umumiy kutubxona yo'q, PX4 interfeysi 7 marta nusxalangan (M-17). Xavfsizlik qatlami (safety filter, failsafe manager) mavjud emas. Eski va xavfli paketlar (`ibvs`, `keyboard`, `vehicle_controller`, `helloworld`) asosiy paketlar bilan birga build qilinadi. Topic nomlari va MAVLink ID'lari qattiq yozilgan, namespace ishlatilmaydi (M-16).

### 3.2 To'g'rilik

Asosiy xatolar: stale detection (C-1), data race (H-2), LightTrack mantiqi (H-5, M-10), ta'sirsiz parametr (M-1), default'lar nomuvofiqligi (H-6), noto'g'ri statistika va grafiklar (L-5, L-6, M-20), sinusoidal model (M-8). Koordinata tizimlari: `R_c2b` (kamera→FRD) va `R_b2n` (ZYX, FRD→NED) to'g'ri. NED tezlik buyruqlari ichki jihatdan izchil. Azimut izohlari esa noto'g'ri (L-4). Klaviatura tugunlarida NED `z` belgisi teskari ishlatilgan (H-9) va `'a'`/`'d'` yo'nalishlari almashgan (L-27).

### 3.3 Parvoz xavfsizligi (eng muhim)

Loyihaning eng zaif qismi:

- arm/mode spam pilotni bekor qiladi (C-2);
- sensor nosozligi failsafe'ga aylanmaydi (C-1, H-3);
- geofence yoki balandlik chegarasi yo'q (H-1);
- timeout va land/RTL yo'q, batareya kuzatilmaydi (H-4);
- "bench test" aslida uchadi (H-7);
- qo'lda boshqarish tugunlari xavfli (H-8, H-9).

Exception yoki crash bo'lganda faqat PX4'ning offboard-loss failsafe'i (`COM_OBL_RC_ACT`) qoladi. Bu SITL tadqiqot platformasi uchun qabul qilinadi, lekin **hozirgi holatda real apparatga o'tkazish mumkin emas**.

### 3.4 Boshqaruv va baholash (guidance / tracking)

- **PNG:** diskret "burchak orttirmasi" ko'rinishida (`σ_d = K·Δq + σ_prev`), `±π` wrap bor (yangi paketlarda), `0.02 rad` deadband ishlatiladi. LOS rate filtrlanmaydi, shuning uchun piksel shovqini to'g'ridan-to'g'ri `×4` kuchayadi. Yaw PD'da `d(ex)` filtrsiz va sampling vaqtiga bog'liq (`/dt` yo'q).
- **Saturatsiya:** elevation clamp va yaw rate clamp bor. Umumiy tezlik vektori cheklanmagan (H-1).
- **"Anti-windup":** `d_v_angle_z` cheksiz to'planadi (trig uchun zararsiz, lekin log'larda chalg'itadi).
- **Tracker:** loss detection mantiqan noto'g'ri (H-5), formula xatolari bor (M-10).
- **Kalibrlash:** fokus masofasi `hFOV` dan to'g'ri hisoblangan (`960/tan(0.602) ≈ 1397`), lekin kamera parametrlari detektor, `vision_png`, `rl` va meta faylda alohida takrorlangan. `camera_info` topic'idan foydalanilmaydi.

### 3.5 Real-time va unumdorlik

`vision_png` 200 Hz control va 40 Hz PNG'ni bitta single-threaded executor'da bajaradi (data race yo'q, bu yaxshi). Detektor `MultiThreadedExecutor` + qo'shimcha thread'dan foydalanadi (H-2). YOLO va LightTrack har biri 4 ta intra-op thread oladi. Hot loop'da allocation (L-12) va yuqori chastotali logging (L-11) bor. Wall timer'lar va qattiq yozilgan `dt` (M-5) jitter'ni hisobga olmaydi.

### 3.6 Kommunikatsiya

PX4 bilan uXRCE-DDS va to'g'ri `sensor_data` QoS ishlatiladi. Kamchiliklar: buyruqlarga `vehicle_command_ack` tekshirilmaydi, xabar yangiligi tekshirilmaydi (C-1, H-3), reconnect mantiqi yo'q (Agent qayta ishga tushsa, tugunlar buni sezmaydi), link autentifikatsiyasiz (M-15).

### 3.7 Kod sifati

Yangi paketlar (`vision_png`, `rl_guidance`) yaxshi tuzilgan va izohlangan. Eski paketlarda o'lik kod, imlo xatolari, header ichidagi non-inline funksiyalar (`los_control.hpp:259-418` — ODR xavfi), `.cpp` faylining `include/` ichida turishi (`uav_vehicle_controller`) uchraydi. Magic number'lar ko'p (`0.8`, `170`, `25`, `0.02`, `200`, `0.0025`). Izohlar bilan kod bir-biriga ziddiyatli joylar ham bor (L-1 ... L-7).

### 3.8 Testlash

**Unit, integratsiya yoki SITL testi umuman yo'q.** Faqat `ament_lint_auto` bor: 89 ta targetdan 33 tasi fail. Tavsiya etilgan testlar:

1. **gtest:** `pixel_to_los` (ma'lum attitude va piksel → kutilgan LOS), `wrap_pi`, `quat_to_euler` (gimbal lock), `png_step` (o'zgarmas LOS → o'zgarmas buyruq), `decode_action` (chegaralar), `SafetyFilter`, LightTrack yordamchi funksiyalari (`c_max` indeksi).
2. **launch_testing:** soxta `RectMsg` + `VehicleOdometry` publisher. Tekshiriladigan narsalar: (a) detection to'xtasa, ≤ 0.5 s ichida TRACK_LOST'ga o'tish; (b) `nav_state` Offboard emas bo'lsa, `vehicle_command` yuborilmasligi; (c) `bench_test` da hech qanday buyruq chiqmasligi.
3. **SITL regressiyasi (headless, CI):** `run_swarm.sh` + `bringup headless:=true`. Uch xil `motion_mode` uchun `min_distance < reach_radius` va `max |v| ≤ speed_cmd` tekshiriladi. Fault injection: kamera bridge'ni o'ldirish, detektorni o'ldirish, `px4_2` GPS'ni to'xtatish.
4. **HITL:** real apparatga o'tishdan oldin arm/disarm, mode-switch override va geofence ssenariylari.

### 3.9 Konfiguratsiya va build

- **Yaxshi:** Docker image, ROS/Gazebo/PX4/XRCE/ORT versiyalari pin qilingan. `setup_px4.sh` retry va tarball strategiyasi bilan puxta yozilgan. Submodul versiyalari izohlangan. Model va CSV yo'llari ROS parametrlari orqali beriladi.
- **Kamchiliklar:** default'lar ikki joyda (H-6), qattiq yozilgan ID'lar (M-16), `latest` release va `/usr/local` (M-21), modellar git'da (M-19).

---

## 4. Baholar (1–10)

| Bo'lim | Baho | Izoh |
| :--- | :---: | :--- |
| Arxitektura va dizayn | 5 | Qatlamlar aniq, lekin umumiy kutubxona va safety qatlami yo'q |
| To'g'rilik | 4 | Bir nechta jiddiy mantiqiy xato va race |
| **Parvoz xavfsizligi** | **2** | Failsafe, geofence, freshness yo'q; arm spam |
| Boshqaruv va baholash | 5 | PNG mantiqan izchil, tracker'da xatolar bor |
| Real-time / unumdorlik | 5 | Asosan yetarli, logging va allocation ortiqcha |
| Kommunikatsiya | 4 | Timeout/ack/autentifikatsiya yo'q |
| Kod sifati | 4 | Yangi kod yaxshi, eski kod va takrorlanish ko'p |
| Testlash | 1 | Faqat linter, ularning ham 37% i fail |
| Konfiguratsiya va build | 6 | Docker va pin'lar yaxshi; default'lar va ID'lar muammoli |
| **Umumiy** | **4** | Yaxshi **SITL tadqiqot prototipi**, lekin **parvozga tayyor emas** |

---

## 5. Eng muhim 10 ta tuzatish (ustuvorlik tartibida)

1. **C-1** — Detection'ni kadr timestamp'i bilan yuborish va guidance'da timeout qo'shish (detektor yoki kamera o'lganda TRACK_LOST'ga o'tish).
2. **C-2** — ARM/SET_MODE spam'ini to'xtatish: Offboard'dan chiqilganda ABORT holatiga o'tish va qayta arm qilmaslik.
3. **H-1** — Umumiy `SafetyFilter`: minimal/maksimal balandlik, radius va umumiy tezlik saturatsiyasi. PX4 geofence'ni yoqish.
4. **H-3 / H-4** — Kirish ma'lumotlarining yaroqliligi va yangiligini tekshirish. TAKE_OFF, TRACK_LOST va DONE uchun timeout → LAND/RTL. Batareyani kuzatish.
5. **H-2** — Detektordagi data race'ni bartaraf etish (1-band bilan birga avtomatik hal bo'ladi).
6. **H-5 / M-10** — LightTrack: confidence asosidagi loss detection, `lr` formulasi, `i % cols`, `std::exp`.
7. **H-7** — `bench_test` ni haqiqiy dry-run'ga aylantirish (hech qanday arm yoki setpoint yubormaslik).
8. **H-8 / H-9 / M-13** — Xavfli eski paketlarni (`uav_keyboard_control`, `uav_vehicle_controller`, `uav_ibvs_control`, `ros2_helloworld`) `COLCON_IGNORE` bilan build'dan chiqarish yoki tuzatish.
9. **H-6 / M-1 / M-4** — Parametrlarni bir manbaga keltirish: `.hpp` va `params.yaml` farqini yo'qotish, `N_png` ni hal qilish, `policy_meta.json` ni yuklash va tekshirish.
10. **3.8 bo'lim** — gtest + launch_testing + headless SITL regressiyasi (fault injection bilan). Shundan keyin M-17 refactoring'i (umumiy `uav_common` kutubxonasi).

---

## 6. Yaxshi qilingan ishlar

- **Muhitni takrorlash mumkin:** Docker image, devcontainer, versiyalar pin qilingan va `setup_px4.sh` sekin tarmoqlar uchun puxta o'ylangan (tarball + partial clone, retry, izohlar sababini tushuntiradi).
- **`run_swarm.sh` readiness check'lari:** har bir bosqich (Agent, Gazebo kamera topic'i, ikkala PX4 topic'i) timeout bilan kutiladi, cleanup trap bor.
- **Kod toza kompilyatsiya qilinadi:** `-Wall -Wextra -Wpedantic` bilan 0 ta warning.
- **Guidance tugunlari single-threaded executor'da ishlaydi:** shu sababli guidance ichida data race yo'q.
- **Koordinata transformatsiyalari to'g'ri:** `R_c2b` (kamera → FRD) va `R_b2n` (ZYX, FRD → NED) to'g'ri, NED tezlik buyruqlari izchil. Yangi paketlarda azimut `±π` wrap bor va PNG'ni o'lchangan tezlikdan emas, oldingi buyruqdan boshlash orqali takeoff'dagi qoldiq tezlik ta'siri hal qilingan (`png_control.cpp:183-187` izohi yaxshi tushuntiradi).
- **RL tugunida xavfsizlik g'oyasi bor:** NaN/exception bo'lganda PNG fallback, latch va hidden state reset. ONNX Runtime CUDA → CPU fallback ham bor.
- **Parametrlash va hujjatlar:** asosiy tugunlar ROS parametrlari va launch override'larini qo'llab-quvvatlaydi, yo'llar uchun mantiqiy default'lar bor. README va DOCKER.md batafsil; parametr ustuvorligi va PX4 talablari (`hover_thrust_estimate`, `NAV_DLL_ACT`, `EKF2_HGT_REF`) aniq yozilgan.
- **Tahlil infratuzilmasi:** CSV statistika va BC dataset yozuvchi ilmiy baholash uchun yaxshi asos.

---

## 7. Phase 2 (tarjima) uchun eslatmalar

- Xitoycha matn **45 ta faylda** bor (submodullardan tashqari). Bundan tashqari `assets/` da **4 ta fayl nomi** xitoycha (`仿真效果.jpg`, `仿真效果.png`, `小目标无人机检测框架.png`, `框架.png`). Ularga README'lar murojaat qiladi.
- Tarjimadan keyin xatti-harakat o'zgarmaganini tekshirish uchun baseline: build OK, 0 warning, lint 89/33.
- Tashqi format bo'lishi mumkin bo'lgan va tarjimadan oldin sizdan so'raladigan joylar: CSV fayllar oxiridagi xitoycha `#` izoh qatorlari (`vision_png_control.cpp:241-246`, `rl_guidance_node.cpp:512-516`) — ular chiqish fayl formatining bir qismi. Shuningdek `.msg` fayllaridagi izohlar.
- Ushbu review'dagi **hech bir tuzatish Phase 2 da qo'llanmaydi** (siz aytganingizdek, ular alohida bosqich).
