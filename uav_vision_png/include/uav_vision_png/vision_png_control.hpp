#pragma once
/*
 * vision_png_control.hpp
 *
 * 基于视觉的比例导引（Vision-based Proportional Navigation Guidance）
 *
 * ┌─────────────────────────────────────────────────────────────────────┐
 * │  导引算法（纯视觉，不读目标位置）                                      │
 * │    输入：/camera_detect_result  (uav_common_msg/RectMsg)             │
 * │          /px4_1/fmu/out/vehicle_odometry   (自身姿态)                │
 * │          /px4_1/fmu/out/vehicle_local_position (自身速度/位置)        │
 * │    输出：/px4_1/fmu/in/trajectory_setpoint  (速度指令)               │
 * │          /px4_1/fmu/in/offboard_control_mode                        │
 * │          /px4_1/fmu/in/vehicle_command                              │
 * │          /vpng_data  (uav_common_msg/Data，导引过程数据，用于绘图)    │
 * ├─────────────────────────────────────────────────────────────────────┤
 * │  统计记录（仅用于数据分析，不参与导引计算）                             │
 * │    输入：/px4_2/fmu/out/vehicle_gps_position (目标真实GPS，统计专用)  │
 * │          /px4_1/fmu/out/vehicle_gps_position (自身GPS，统计专用)      │
 * │    输出：pursuit_stats.csv（记录追踪全程数据）                       │
 * └─────────────────────────────────────────────────────────────────────┘
 *
 * 算法原理：
 *   1. 从像素坐标 (cx, cy) 计算 LOS 方位角与仰角：
 *        ex = cx - image_cx,  ey = cy - image_cy
 *        LOS_cam = [ex, ey, foc]  (相机坐标系)
 *        LOS_ned = R_b2n * R_c2b * LOS_cam
 *        LOS_angle_v = atan2(LOS_ned_z, sqrt(x²+y²))
 *        LOS_angle_z = atan2(LOS_ned_x, LOS_ned_y)
 *   2. 比例导引（PNG）：
 *        dσ_v = LOS_angle_v - last_LOS_angle_v
 *        dσ_z = LOS_angle_z - last_LOS_angle_z
 *        θ_v_cmd = N * dσ_v + last_θ_v
 *        θ_z_cmd = N * dσ_z + last_θ_z
 *   3. 期望速度：
 *        vx = cos(θ_v_cmd)*sin(θ_z_cmd) * speed   (NED North)
 *        vy = cos(θ_v_cmd)*cos(θ_z_cmd) * speed   (NED East)
 *        vz = sin(θ_v_cmd) * speed                 (NED Down)
 */

#include <cmath>
#include <rclcpp/rclcpp.hpp>
#include <Eigen/Dense>
#include <fstream>
#include <string>
#include <array>
#include <chrono>
#include <deque>

// PX4 消息
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <px4_msgs/msg/sensor_gps.hpp>
#include <px4_msgs/msg/hover_thrust_estimate.hpp>

// 自定义消息
#include <uav_common_msg/msg/rect_msg.hpp>
#include <uav_common_msg/msg/target_state_msg.hpp>
#include <uav_common_msg/msg/data.hpp>

// 地理坐标库（仅统计模块使用）
#include <GeographicLib/LocalCartesian.hpp>

// ============================================================
//  类型别名
// ============================================================
using OffboardControlMode  = px4_msgs::msg::OffboardControlMode;
using TrajectorySetpoint   = px4_msgs::msg::TrajectorySetpoint;
using VehicleCommand       = px4_msgs::msg::VehicleCommand;
using VehicleStatus        = px4_msgs::msg::VehicleStatus;
using VehicleOdometry      = px4_msgs::msg::VehicleOdometry;
using VehicleLocalPosition = px4_msgs::msg::VehicleLocalPosition;
using SensorGps            = px4_msgs::msg::SensorGps;
using HoverThrustEstimate  = px4_msgs::msg::HoverThrustEstimate;
using RectMsg              = uav_common_msg::msg::RectMsg;
using TargetStateMsg       = uav_common_msg::msg::TargetStateMsg;
using DataMsg              = uav_common_msg::msg::Data;

// ============================================================
//  状态机枚举
// ============================================================
enum class VpngState : uint8_t {
    TAKE_OFF,       // 起飞到待机高度，等待悬停推力收敛
    SEARCHING,      // 已到高度，等待视觉检测到目标
    PURSUIT,      // 视觉 PNG 导引追踪中
    TRACK_LOST,     // 目标丢失，回到待机高度扫描搜索
    // 接触不再是导引状态：GPS 距离只用于统计（±1 m 误差会导致提前"接触"并停止导引），导引一直追到底
    WAIT_TARGET,    // launch_on_detect: on the ground, nothing commanded; a confirmed detection arms and takes off
    ABORTED         // pilot / failsafe took over (left offboard or disarmed) or no-target RTL: no more commands
};

// ============================================================
//  VisionPNG 节点
// ============================================================
class VisionPNG : public rclcpp::Node
{
public:
    VisionPNG();
    ~VisionPNG();

private:
    // ----------------------------------------------------------
    //  核心控制循环
    // ----------------------------------------------------------
    void control_loop();          ///< 200 Hz 姿态/发布循环
    void png_calculate();         ///< 20  Hz 视觉 PNG LOS 计算

    // ----------------------------------------------------------
    //  状态机各阶段处理
    // ----------------------------------------------------------
    void handle_takeoff();
    void handle_searching();
    void handle_pursuit();
    void handle_track_lost();
    void handle_wait_target();
    bool no_target_timeout();     ///< SEARCHING / TRACK_LOST longer than no_target_rtl_s: LAND / RTL + ABORTED
    void abort_guidance(const std::string& reason);
    void set_state(VpngState next, const std::string& reason);

    // ----------------------------------------------------------
    //  目标运动估计 + 末段盲飞拦截（仅视觉 + 自身位置，不读目标 GPS）
    // ----------------------------------------------------------
    Eigen::Vector3d los_ned(double ex, double ey) const;  ///< 像素误差 → NED LOS 单位向量（当前姿态）
    Eigen::Vector3d los_ned(double ex, double ey, double roll, double pitch, double yaw) const;
    struct PoseSample { double t; double roll, pitch, yaw; Eigen::Vector3d p; };
    bool pose_at(double t, PoseSample& out) const;         ///< 按时间插值自身姿态/位置（对齐图像时刻）
    void update_target_estimate();    ///< 有效 LOCKED bbox 时更新目标位置/速度估计（图像时刻）
    void update_target_estimate_regression();  ///< bbox range + LOS, least-squares velocity (fallback)
    bool apply_detector_state(double ts, const Eigen::Vector3d& p_own);  ///< TargetKF3D state, if usable
    bool terminal_intercept_cmd(float& vx, float& vy, float& vz, float& yaw_rate);

    // ----------------------------------------------------------
    //  PX4 发布辅助
    // ----------------------------------------------------------
    void ensure_armed_offboard();
    void publish_offboard_position_mode();
    void publish_offboard_velocity_mode();
    void publish_offboard_att_mode();
    void publish_position_setpoint(float x, float y, float z, float yaw = std::nanf(""));
    void publish_velocity_setpoint(float vx, float vy, float vz, float yaw_rate = 0.0f);
    void publish_vehicle_command(uint16_t command, float p1 = 0.0f, float p2 = 0.0f);

    // ----------------------------------------------------------
    //  统计 / CSV 记录（不参与导引）
    // ----------------------------------------------------------
    void save_stats_to_csv();

    // ----------------------------------------------------------
    //  任务日志（mission_events.log + mission_telemetry.csv）
    // ----------------------------------------------------------
    void log_event(const std::string& text, bool warn = false);
    void write_telemetry();        ///< 10 Hz 遥测行
    void log_progress();           ///< PURSUIT 中每秒一条可读进度
    void log_summary();            ///< 任务总结（DONE 或节点退出时）

    // ----------------------------------------------------------
    //  定时器
    // ----------------------------------------------------------
    rclcpp::TimerBase::SharedPtr timer_control_;   ///< 200 Hz
    rclcpp::TimerBase::SharedPtr timer_png_;       ///< 20  Hz

    // ----------------------------------------------------------
    //  发布者
    // ----------------------------------------------------------
    rclcpp::Publisher<OffboardControlMode>::SharedPtr  offboard_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr   traj_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr       cmd_pub_;
    rclcpp::Publisher<DataMsg>::SharedPtr              data_pub_;   ///< /vpng_data 调试数据

    // ----------------------------------------------------------
    //  订阅者 —— 导引用
    // ----------------------------------------------------------
    rclcpp::Subscription<RectMsg>::SharedPtr            detect_sub_;        ///< 视觉检测结果（导引核心输入）
    rclcpp::Subscription<TargetStateMsg>::SharedPtr     target_state_sub_;  ///< 检测器 TargetKF3D 状态 (/target_state)
    rclcpp::Subscription<VehicleOdometry>::SharedPtr    odometry_sub_;      ///< 自身姿态
    rclcpp::Subscription<VehicleLocalPosition>::SharedPtr  local_pos_sub_;  ///< 自身速度/位置
    rclcpp::Subscription<VehicleStatus>::SharedPtr      status_sub_;        ///< 飞行状态
    rclcpp::Subscription<HoverThrustEstimate>::SharedPtr hover_sub_;        ///< 悬停推力估计

    // ----------------------------------------------------------
    //  订阅者 —— 纯统计用（导引算法禁止使用这些数据）
    // ----------------------------------------------------------
    rclcpp::Subscription<SensorGps>::SharedPtr self_gps_sub_;    ///< 自身 GPS（统计坐标建立）
    rclcpp::Subscription<SensorGps>::SharedPtr target_gps_sub_;  ///< 目标 GPS（仅统计）

    // ===========================================================
    //  ██  导引相关成员变量  ██
    // ===========================================================

    // ---- 相机内参（IMX214 @ OAK-D Lite，SDF: hFOV=1.204rad, 1920x1080）----
    // focal = (1920/2) / tan(1.204/2) = 960 / tan(0.602) = 1397.2 px
    double focal_length_  = 1397.2; ///< 焦距（像素）
    int    image_width_   = 1920;   ///< 图像宽度（像素）
    int    image_height_  = 1080;   ///< 图像高度（像素）

    // 相机→机体坐标系旋转矩阵 R_c2b
    // 与 los_control.cpp 保持一致：Cx→By, Cy→Bz, Cz→Bx
    Eigen::Matrix3d R_c2b_;
    double camera_pitch_deg_ = 0.0;  ///< 相机上仰安装角 (deg, + = 向上)，高速前倾时目标仍在画面内

    // ---- 最新检测结果 ----
    int detect_x_      = 0;   ///< bbox 左上角 x（像素）
    int detect_y_      = 0;   ///< bbox 左上角 y（像素）
    int detect_w_      = -1;  ///< bbox 宽度；-1 = 目标丢失
    int detect_h_      = 0;   ///< bbox 高度
    bool detect_fresh_ = false;  ///< 是否有新检测帧
    uint8_t detect_status_ = RectMsg::STATUS_SEARCHING;  ///< 检测器锁定状态
    float   detect_score_  = 0.0f;
    rclcpp::Time last_detect_rx_;       ///< 最近一次收到检测消息的时间
    bool    detect_rx_ok_  = false;
    double  detect_timeout_s_ = 0.3;    ///< 检测器停发超过此时间 → 视为丢失
    int     last_lock_w_   = 0;         ///< 最近一次有效 bbox 宽度（判断是否已近距离）
    rclcpp::Time lost_since_;           ///< 本次丢失开始时间

    // 连续丢失帧计数与阈值
    int lost_frames_   = 0;
    int lost_thresh_   = 45;   ///< 超过此值切换到 TRACK_LOST（原地搜索）
    int coast_thresh_  = 15;   ///< 低于此值时惯性续飞（约 0.5s@30Hz）
    // TRACK_LOST 搜索：回到 standby_altitude，同时向目标离开画面的一侧匀速偏航扫描
    double search_yaw_rate_    = 0.5;  ///< 扫描偏航率 (rad/s)，约 12.6 s 转一圈
    double search_climb_speed_ = 1.5;  ///< 回到待机高度的最大垂直速度 (m/s)
    // SEARCHING 扇区扫描：以起飞完成时的航向为中心，来回偏航 ±search_sector_deg/2
    double search_sector_deg_ = 160.0; ///< 扫描扇区 (deg)，<=0 关闭（原地悬停不转）
    double search_scan_rate_  = 0.35;  ///< 扇区扫描偏航率 (rad/s)
    double scan_center_yaw_   = 0.0;   ///< 扇区中心航向 (rad, NED)
    float  scan_dir_          = 1.0f;  ///< 当前扫描方向 +1 右 / -1 左

    // 进入 PURSUIT 前需要连续 LOCKED 帧数（单帧小框误检不触发追踪）
    int relock_confirm_frames_ = 3;
    int lock_streak_           = 0;    ///< 当前连续 LOCKED 帧数

    // 最低高度保护：所有速度指令的下降速度限制为 alt_floor_gain_*(alt - min_altitude_)，
    // 低于 min_altitude_ 时强制上升
    double min_altitude_   = 2.0;     ///< m（正值，地面以上）
    double alt_floor_gain_ = 1.0;     ///< 1/s

    // ---- 自身状态（导引使用）----
    double roll_  = 0.0;
    double pitch_ = 0.0;
    double yaw_   = 0.0;

    float vx_ = 0.0f;   ///< 自身速度 NED（来自 VehicleLocalPosition）
    float vy_ = 0.0f;
    float vz_ = 0.0f;

    float local_x_ = 0.0f;  ///< 自身 NED x（仅日志）
    float local_y_ = 0.0f;  ///< 自身 NED y（仅日志）
    float local_z_ = 0.0f;  ///< 自身 NED z（相对 EKF 原点 = 上电位置）
    // EKF 原点离地高度 (m)：Poligon hover_start 时 PX4 在 1.5 m 空中上电，本地 z=0 即离地 1.5 m
    double start_agl_m_ = 0.0;
    /// Local NED z of the ground level. Airborne start (start_agl_m_ > 0): the declared start_agl_m_
    /// (EKF origin = power-on point, ground is start_agl_m_ below it). Ground start: latched from the
    /// measured local z when TAKE_OFF begins, because the EKF z origin (baro) need not be the ground
    float ground_z_ = 0.0f;
    /// 离地高度 (m)
    float agl() const { return ground_z_ - local_z_; }
    /// standby_altitude_（相对地面）对应的本地 NED z
    float standby_z() const { return (float)standby_altitude_ + ground_z_; }

    float hover_thrust_    = 0.5f;
    bool  hover_thrust_ok_ = false;
    bool  offboard_active_ = false;
    bool  armed_           = false;
    rclcpp::Time last_cmd_sent_{0, 0, RCL_ROS_TIME};  ///< arm/mode 指令节流（仅状态不符时 2 Hz 重发）

    // ---- PNG 导引状态 ----
    double LOS_angle_v_      = 0.0;  ///< 当前俯仰 LOS 角
    double LOS_angle_z_      = 0.0;  ///< 当前方位 LOS 角
    double last_LOS_angle_v_ = 0.0;
    double last_LOS_angle_z_ = 0.0;

    double d_v_angle_v_  = 0.0;   ///< 期望速度仰角
    double d_v_angle_z_  = 0.0;   ///< 期望速度方位角
    double last_v_angle_v_ = 0.0;
    double last_v_angle_z_ = 0.0;

    Eigen::Vector3d LOS_vec_;       ///< 当前 LOS 向量（NED）
    Eigen::Vector3d last_LOS_vec_;  ///< 上一帧 LOS 向量（用于检测重复帧）

    double ex_ = 0.0;  ///< 像素误差 x（相对图像中心）
    double ey_ = 0.0;  ///< 像素误差 y

    // PNG 参数
    double N_png_    = 4.0;   ///< 比例导引系数（导航增益）
    double speed_cmd_ = 8.0; ///< 追踪速度（m/s），锁定后直接使用（不再 |V|+d_gain 渐进加速）
    double max_accel_ = 4.0; ///< 速度指令变化率上限 (m/s²)，限制机体倾角使目标留在相机视场内；<=0 关闭
    Eigen::Vector3f sp_v_{0, 0, 0};                    ///< 限幅后的速度指令
    bool sp_slew_init_ = false;
    rclcpp::Time last_sp_time_{0, 0, RCL_ROS_TIME};
    double kv_      = 4.0;   ///< 俯仰 PNG 增益（与 los_control kv 对应）
    double kz_       = 4.0;   ///< 方位 PNG 增益（与 los_control kz 对应）

    // 偏航跟踪控制（主动 Yaw 跟踪，保持目标在视场中心）
    // d_yaw = k1_yaw * ex + k2_yaw * d(ex)  [rad/s]
    // 图像宽 1920px，中心960px，最大误差960px
    // 期望最大偏航率约 0.8 rad/s → k1_yaw ≈ 0.8/960 ≈ 0.0008
    double k1_yaw_  = 0.0008;   ///< 像素误差比例项增益（rad/s per pixel）
    double k2_yaw_  = 0.0002;   ///< 像素误差微分项增益（rad/s per pixel/frame）
    double d_yaw_   = 0.0;      ///< 当前偏航角速率指令（rad/s）
    double last_ex_ = 0.0;
    // Yaw tracking on the attitude-compensated NED LOS azimuth: P on (azimuth - yaw) plus a feedforward
    // of the filtered azimuth rate (a P law on ex alone lagged ~600 px behind a 0.7 rad/s orbit)
    double yaw_ff_gain_  = 1.0;     ///< azimuth-rate feedforward gain (0 = off)
    double yaw_ff_tau_s_ = 0.15;    ///< low-pass time constant of the azimuth rate (s)
    double yaw_rate_max_ = 2.5;     ///< |yaw rate command| limit (rad/s)
    double search_descend_speed_ = 5.0;  ///< TRACK_LOST max descent speed back to standby (m/s)
    double last_az_      = 0.0;     ///< LOS azimuth of the previous detection (rad, north = 0, clockwise)
    double last_az_t_    = -1.0;    ///< its image time (s), < 0 = none
    double az_rate_      = 0.0;     ///< filtered LOS azimuth rate (rad/s)

    // 垂直视场补偿增益：抵消前飞低头导致相机下倾
    // ey<0 目标在画面上方（图像坐标 y 向下）→ vz_ey=k_ey*ey<0 → vz_cmd 减小 → UAV 上升
    // 图像高 1080px，最大误差 540px，期望最大补偿 3 m/s
    // k_ey = 3.0 / 540 ≈ 0.0056 m/s per pixel
    double k_ey_    = 0.0056;   ///< ey→vz 垂直补偿增益（m/s per pixel）

    // 惯性续飞缓存（目标丢失时保持上一帧速度指令继续飞行）
    float coast_vx_ = 0.0f;  ///< 惯性续飞 vx 缓存
    float coast_vy_ = 0.0f;  ///< 惯性续飞 vy 缓存
    float coast_vz_ = 0.0f;  ///< 惯性续飞 vz 缓存
    float coast_yaw_= 0.0f;  ///< 惯性续飞 yawspeed 缓存

    bool coasting_ = false;    ///< 已记录本次惯性续飞（日志去重）
    bool braking_ = false;     ///< 惯性续飞结束仍丢失：刹车悬停等待（日志去重）

    // ---- 末段盲飞拦截 ----
    // 距离由 bbox 宽度估计：R = focal * target_width_m / bbox_w。目标位置 = 自身位置 + R * LOS，
    // 目标速度 = 最近 target_vel_window_s 内位置的线性回归斜率。
    // 丢失时若 R < terminal_range_m：按估计的目标运动外推，以 speed_cmd 飞向拦截点（碰撞航线），
    // 持续 min(t_go + terminal_margin_s, terminal_max_s)，期间不刹车、不爬升
    double target_width_m_      = 0.75;  ///< 目标视宽 (m)，由 GPS 距离 × bbox 标定（s7_analog f=225: 10-15 m 中位数 0.75）
    // bbox 宽度低于此值时检测器框有下限（45 m 处真值 3.5 px，框 7 px），距离估计无效 → range_est_ = -1
    int    range_min_bbox_px_   = 10;
    // 速度方向向实测 LOS 混合：0 = 纯 PNG，1 = 纯追踪（静止目标）
    double pursuit_mix_         = 0.0;
    // 纯追踪分支（pursuit_mix > 0）：从下方接近（目标保持在天空背景）+ 速度滞后补偿
    double approach_below_deg_  = 0.0;   ///< 速度方向比 LOS 低的角度 (deg)，0 = 关闭
    double fov_guard_top_frac_  = 0.25;  ///< 目标中心在画面上方此比例内：不再加速（一半以内：减速）；0 = 关闭
    double fov_guard_decel_ms_  = 3.0;
    double max_accel_lat_       = 15.0;
    double max_jerk_lat_        = 60.0;  ///< 横向加速度变化率限幅 (m/s³)，0 = 关闭（15 m/s² 需 0.25 s）
    double image_latency_s_     = 0.017; ///< 图像到达时间戳 - 采集时刻 (s)，姿态按采集时刻取
    Eigen::Vector3f sp_a_lat_ = Eigen::Vector3f::Zero();  ///< 上一周期横向加速度指令  ///< 速度指令方向变化（垂直于当前指令）的加速度限幅 (m/s²)；0 = 与 max_accel 合并   ///< 视场保护减速时速度指令低于当前速度的量 (m/s)
    double below_blend_range_m_ = 16.0;  ///< 估计距离低于此值开始减小偏置
    double below_final_range_m_ = 7.0;   ///< 估计距离低于此值偏置为 0（纯追踪）
    double los_perp_gain_       = 0.0;   ///< 实测速度垂直于期望方向分量的补偿增益
    double terminal_range_m_    = 12.0;
    double terminal_margin_s_   = 0.5;
    double terminal_max_s_      = 3.0;
    double target_vel_window_s_ = 0.6;
    double max_target_speed_    = 15.0;  ///< 超过此值的速度估计视为噪声，置零
    // 近距离减速：估计距离 < approach_range_m 时速度指令降到 approach_speed（<=0 关闭）。
    // 检测器每米得到更多帧，盲飞段更短，PNG 修正横向误差的时间更长
    double approach_range_m_    = 15.0;
    double approach_speed_      = 0.0;
    double current_speed_cmd() const;   ///< 按 range_est_ 选择 speed_cmd / approach_speed
    double ey_level_ = 0.0;             ///< 姿态补偿后的垂直误差（等效像素），垂直补偿用
    // 近距离（range_est_ < close_range_m）：放宽速度指令加速度限幅、提高偏航增益
    double close_range_m_       = 10.0;
    double max_accel_close_     = 8.0;
    double k1_yaw_close_        = 0.0012;
    bool is_close() const;
    // Terminal speed hold: below hold_speed_range_m (est.) the speed command is frozen at the speed
    // reached on entry, so the whole acceleration budget goes to steering and the pitch stops changing.
    double hold_speed_range_m_  = 0.0;   ///< 0 = off
    double hold_speed_ms_       = -1.0;  ///< latched speed, < 0 = not latched
    double hold_speed_min_ms_   = 20.0;  ///< floor for the latched speed (m/s)
    // Mid-range aim correction: below png_boost_range_m (est.) PNG gain x png_gain_boost, the
    // cross-track jerk limit becomes max_jerk_lat_boost and the velocity lag perpendicular to the PNG
    // direction is fed back with png_lag_gain. The last ~10 m (~0.25 s at 40 m/s) is too short to fix aim.
    double png_boost_range_m_   = 0.0;   ///< 0 = off
    double png_gain_boost_      = 1.0;
    double max_jerk_lat_boost_  = 0.0;   ///< <= 0: keep max_jerk_lat
    double png_lag_gain_        = 0.0;
    bool in_boost() const;
    // PNG update: the old 0.02 rad LOS deadband froze the heading for 1.3 s (63 -> 31 m) at 34 m/s and
    // stepped it 4.6 deg at a time (run 20261101_204542). Now every frame, on low-pass filtered LOS angles.
    double png_los_deadband_rad_ = 0.0;   ///< 0.02 = old behaviour
    double png_los_tau_s_        = 0.05;  ///< LOS angle low-pass time constant (s), 0 = raw
    double los_f_v_ = 0.0, los_f_z_ = 0.0, los_f_t_ = -1.0;   ///< filtered LOS angles, their image time
    // png_mode 1 (true PN anchored on the ACTUAL velocity): a = N * Vc * (Omega x u_los),
    // direction = v_actual + a * png_tau_v_s. Mode 0 integrated the COMMANDED angle; with PX4 trailing the
    // command by 0.4-0.5 s the heading overshot -15 -> +25 deg while the LOS moved 3.5 -> 12 deg (run 20261101_205843)
    int    png_mode_            = 0;      ///< 0 = angle integral (old), 1 = rate PN on actual velocity
    double png_tau_v_s_         = 0.5;    ///< velocity lead: setpoint offset = a * tau (~PX4 velocity lag)
    double png_rate_tau_s_      = 0.1;    ///< LOS rate low-pass time constant (s)
    double png_rate_min_speed_  = 5.0;    ///< below this |v| the base direction is filled up along the LOS
    double png_max_accel_       = 30.0;   ///< clamp on |a| before it becomes a direction (m/s^2)
    double png_heading_err_max_deg_ = 25.0;  ///< velocity-LOS angle PN may keep (lead); beyond it: pursuit
    double png_heading_err_gain_    = 2.0;   ///< turn rate per rad of excess angle (1/s); 0 = off
    // png_mode 2 (LOS-anchored PN): dir = sqrt(1-|l|^2) u + l, l = l_pn + l_ct (see png_calculate)
    double png_lead_max_deg_ = 35.0;   ///< clamp on the lead angle
    double png_ct_gain_      = 1.0;    ///< collision-triangle feedforward weight (0 = pure PN lead)
    double png_ct_tau_s_     = 0.3;    ///< low-pass on the feedforward (s)
    double png2_lag_gain_    = 0.7;    ///< actual-velocity cross-track lag fed back (mode 2)
    double png_lead_reset_deg_ = 50.0; ///< velocity-LOS angle beyond which l_pn bleeds off (passed / sideways)
    double png_lead_decay_s_   = 0.2;  ///< time constant of that bleed (s)
    double tgt_vel_good_t_   = -1.0;   ///< stamp of the last accepted target velocity (regression)
    Eigen::Vector3d png_w_   = Eigen::Vector3d::Zero();   ///< target velocity perp to the LOS (m/s), lead = w / V
    double lead_deg_         = 0.0;    ///< total lead angle (log)
    double apn_deg_          = 0.0;    ///< APN part of the lead (log)
    double png_apn_gain_     = 1.0;    ///< target-acceleration lead weight (0 = off)
    double png_apn_tgo_max_s_ = 1.5;   ///< t_go cap for the APN / TERMINAL acceleration terms (s)
    double png_apn_max_acc_  = 8.0;    ///< clamp on the estimated target acceleration (m/s^2)
    Eigen::Vector3d tgt_acc_est_{0, 0, 0};   ///< target acceleration (Singer KF3D, local NED)
    bool   tgt_acc_ok_       = false;
    double tgt_acc_t_        = -1.0;
    double he_angle_deg_ = 0.0;              ///< velocity-LOS angle (log)
    bool   he_active_    = false;            ///< heading-error guard acting (log)
    Eigen::Vector3d los_u_prev_ = Eigen::Vector3d::Zero();
    double los_u_t_             = -1.0;
    Eigen::Vector3d los_omega_  = Eigen::Vector3d::Zero();   ///< filtered LOS rotation rate (rad/s, NED)
    Eigen::Vector3d png_a_cmd_  = Eigen::Vector3d::Zero();   ///< last PN acceleration (log)

    struct TargetSample { double t; Eigen::Vector3d p; };
    std::deque<TargetSample> tgt_samples_;
    // 自身姿态/位置历史（接收时刻，约 1 s）：检测结果对应的是图像时刻（header.stamp），
    // 用当前姿态会把检测延迟 × 机体角速度变成目标位置误差（实测目标速度估计 |vd| 中位数 4 m/s）
    std::deque<PoseSample> pose_hist_;
    double detect_stamp_s_ = 0.0;               ///< 最新检测的图像时刻 (s)
    double          range_est_ = -1.0;          ///< bbox 估计距离 (m)，-1 = 无
    Eigen::Vector3d tgt_pos_est_{0, 0, 0};      ///< 目标位置估计（本地 NED，最后一次有效 bbox 时刻）
    Eigen::Vector3d tgt_vel_est_{0, 0, 0};      ///< 目标速度估计（本地 NED）
    double          tgt_est_t_  = 0.0;          ///< tgt_pos_est_ 的时刻 (s)
    bool            tgt_est_ok_ = false;
    // Target state source (2026-11-02). 0 = bbox regression only; 1 = detector TargetKF3D (/target_state)
    // when usable, regression otherwise. Offline vs Poligon truth (12 patrol runs 202159-210850): KF3D
    // velocity across the LOS median 0.69/0.74 m/s at <15/15-30 m vs regression 1.16/1.38; along the LOS it
    // is bad (median 11 m/s at 30-60 m, box-width range) and its first ~30 updates are unconverged (p90 > 10 m/s)
    int    target_state_source_       = 1;
    int    target_state_min_updates_  = 30;    ///< KF3D measurements fused before guidance trusts it
    double target_state_max_age_s_    = 0.15;  ///< max time since its last fused measurement / msg stamp gap
    bool   target_state_vel_perp_only_ = true; ///< drop the velocity component along the LOS (as regression)
    double target_state_max_range_m_   = 30.0; ///< KF3D used only when range_est_ is below this; <= 0: any
    TargetStateMsg target_state_;              ///< latest /target_state
    bool   target_state_rx_ = false;
    int    tgt_src_ = 0;                       ///< source of the current estimate: 0 regression, 1 KF3D (log)
    bool            terminal_active_ = false;
    double          terminal_until_  = 0.0;     ///< 末段盲飞截止时刻 (s)

    bool png_initialized_ = false;

    // 起飞参数
    double standby_altitude_  = -6.0;  ///< 相对地面的 NED z（负值 = 离地高度），本地 z 见 standby_z()
    int    takeoff_counter_   = 0;
    double takeoff_alt_ok_since_ = -1.0;  ///< 空中上电：已 ARM 且高度到位的起始时刻 (s)，-1 = 未到位
    int    takeoff_frames_    = 500;   ///< 起飞预热帧数（5ms × 500 = 2.5s）
    double takeoff_hold_s_    = 2.0;   ///< armed + within 0.5 m of standby for this long = takeoff done (no hover estimate)
    float  takeoff_x_ = 0.0f, takeoff_y_ = 0.0f;  ///< local NED x/y latched when TAKE_OFF starts (climb in place)
    float  takeoff_target_z_ = 0.0f;              ///< local NED z commanded during TAKE_OFF: min(standby_z, release z)
    float  takeoff_yaw_ = 0.0f;                   ///< heading latched when TAKE_OFF starts (held during the climb)
    bool   takeoff_xy_init_ = false;
    double takeoff_timeout_s_ = 30.0;  ///< TAKE_OFF longer than this: give up (LAND in place if armed, never disarm in the air); <= 0: never
    bool   odom_rx_ = false;           ///< vehicle_odometry received at least once (yaw_ is valid)
    // Freshness of the PX4 inputs TAKE_OFF latches its reference from (ROS time, s; 0 = never)
    double last_status_s_ = 0.0, last_local_pos_s_ = 0.0, last_odom_s_ = 0.0;  ///< local_pos: last VALID message
    double takeoff_climb_speed_ = 1.0; ///< m/s the TAKE_OFF z setpoint is ramped at (<= 0: step straight to the target)
    float  takeoff_sp_z_ = 0.0f;       ///< ramped z setpoint
    double takeoff_sp_t_ = 0.0;        ///< ROS time of the last ramp update (s)

    // Onboard operation (real vehicle)
    bool   launch_on_detect_   = false; ///< start in WAIT_TARGET: arm + take off only after a confirmed detection
    int    launch_confirm_frames_ = 3;  ///< consecutive LOCKED detector frames (new images) needed to launch
    double no_target_rtl_s_    = 0.0;   ///< SEARCHING / TRACK_LOST longer than this: no_target_action and stop (<= 0: never)
    std::string no_target_action_ = "land";  ///< "land": land in place | "rtl": return to launch
    bool   abort_on_takeover_  = true;  ///< leaving offboard / disarming after offboard was active stops guidance
    int    target_system_param_ = 0;    ///< MAVLink system id for vehicle_command; 0 = from vehicle_status
    uint8_t target_system_     = 0;     ///< in use; 0 = unknown yet (no command sent)
    bool   status_rx_          = false;
    bool   local_pos_rx_       = false;
    bool   preflight_ok_       = false;
    bool   offboard_engaged_   = false; ///< armed + offboard seen at least once in this run
    double state_since_s_      = 0.0;   ///< ROS time the current state was entered
    double last_det_stamp_     = -1.0;  ///< header.stamp of the last detector message (dedupe of republished results)

    // 状态机
    VpngState state_ = VpngState::TAKE_OFF;   // WAIT_TARGET when launch_on_detect

    // 时间戳（毫秒）
    int64_t detect_timestamp_  = 0;  ///< 最新检测帧时间
    int64_t control_timestamp_ = 0;  ///< 控制循环时间
    int64_t time_diff_         = 0;  ///< 检测与控制的时间差（ms）

    // ===========================================================
    //  ██  统计记录成员变量（不参与导引）██
    // ===========================================================
    // 坐标系（以 px4_1 首次 GPS 为原点）
    GeographicLib::LocalCartesian lc_stats_;
    bool lc_stats_init_ = false;

    Eigen::Vector3f self_pos_stats_   = {0, 0, 0};  ///< 自身位置（NED，统计用）
    Eigen::Vector3f target_pos_stats_ = {0, 0, 0};  ///< 目标位置（NED，统计用，导引禁用）
    bool target_pos_ok_ = false;

    // 接触判定半径（统计用）
    float reach_radius_ = 0.8f;

    // CSV 文件
    std::ofstream csv_file_;
    std::string   csv_path_;  ///< 空 = ~/ros2_ws/logs/uav_vision_png/vpng_pursuit_stats.csv

    // ---- 任务日志 ----
    std::string   log_dir_;      ///< 空 = csv_path 所在目录
    std::ofstream events_log_;
    std::ofstream telemetry_csv_;
    rclcpp::Time  start_time_;
    rclcpp::TimerBase::SharedPtr timer_log_;   ///< 10 Hz

    // 最近一次下发的指令（日志用）
    std::string cmd_mode_ = "none";            ///< position / velocity
    float cmd_x_ = NAN, cmd_y_ = NAN, cmd_z_ = NAN;      ///< 位置指令
    float cmd_vx_ = 0.f, cmd_vy_ = 0.f, cmd_vz_ = 0.f, cmd_yaw_rate_ = 0.f;

    // 飞行统计
    struct MissionStats {
        bool   pos_init        = false;
        Eigen::Vector3f last_pos {0, 0, 0};
        double flown_total_m   = 0.0;   ///< 累计飞行路程
        double flown_pursuit_m  = 0.0;   ///< 进入 PURSUIT 后的路程
        double max_speed       = 0.0;   ///< PURSUIT 中最大速度
        double speed_sum       = 0.0;
        int    speed_samples   = 0;
        double pursuit_start_dist = -1.0;///< 开始追踪时的真实距离（GPS）
        double prev_dist       = -1.0;
        double prev_dist_t     = 0.0;
        double closing_speed   = 0.0;   ///< 接近速度（距离减小为正）
        double t_takeoff_done  = -1.0;
        double t_lock          = -1.0;  ///< 首次进入 PURSUIT
        double t_contact        = -1.0;
        int    lock_count      = 0;
        int    lost_count      = 0;
        float  dist            = -1.0f; ///< 当前真实距离（GPS，仅统计）
        bool   summary_written = false;
    } mission_;
    int progress_tick_ = 0;

    // 追踪统计摘要
    struct PursuitStats {
        int    total_detect_frames  = 0;  ///< 总检测帧数
        int    lost_frames_total    = 0;  ///< 累计丢失帧数
        double min_distance         = 1e9;///< 最近接距离（m）
        double contact_time       = -1.0;///< 接触时刻（ROS 时间 s）
        bool   contact_recorded         = false;
    } stats_;
};
