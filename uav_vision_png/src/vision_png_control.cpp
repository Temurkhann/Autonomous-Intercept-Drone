/**
 * vision_png_control.cpp
 *
 * 基于视觉的比例导引（Vision-based PNG）实现
 *
 * ┌──────────────────────────────────────────────────────────────┐
 * │  导引算法（纯视觉，严禁使用目标 GPS）                          │
 * │    1. 从像素坐标 → 相机系 LOS 向量                           │
 * │    2. R_c2b * R_b2n 旋转到 NED 系                           │
 * │    3. PNG：d_v_angle = N * dLOS + last_v_angle              │
 * │    4. 速度指令：vx/vy/vz                                      │
 * ├──────────────────────────────────────────────────────────────┤
 * │  统计记录（仅用于数据分析，不参与导引计算）                     │
 * │    订阅 px4_2 GPS → LocalCartesian → 计算真实距离 → CSV       │
 * └──────────────────────────────────────────────────────────────┘
 *
 * 参考：
 *   uav_ibvs_control/src/los_control.cpp    —— 视觉 LOS 计算方式
 *   uav_png_pursuit/src/png_control.cpp   —— PNG 状态机框架
 *   include/uav_vision_png/vision_png_control.hpp
 */

#include "uav_vision_png/vision_png_control.hpp"
#include <iomanip>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <sstream>

// 默认日志位置：~/ros2_ws/logs/<package>/<file>
static std::string default_log_path(const std::string& pkg, const std::string& file)
{
    const char* home = std::getenv("HOME");
    return std::string(home ? home : ".") + "/ros2_ws/logs/" + pkg + "/" + file;
}

static const char* state_name(VpngState s)
{
    switch (s) {
    case VpngState::TAKE_OFF:   return "TAKE_OFF";
    case VpngState::SEARCHING:  return "SEARCHING";
    case VpngState::PURSUIT:  return "PURSUIT";
    case VpngState::TRACK_LOST: return "TRACK_LOST";
    case VpngState::WAIT_TARGET: return "WAIT_TARGET";
    case VpngState::ABORTED:    return "ABORTED";
    }
    return "?";
}

static const char* det_status_name(uint8_t s)
{
    switch (s) {
    case RectMsg::STATUS_SEARCHING: return "SEARCHING";
    case RectMsg::STATUS_CANDIDATE: return "CANDIDATE";
    case RectMsg::STATUS_LOCKED:    return "LOCKED";
    case RectMsg::STATUS_NO_CAMERA: return "NO_CAMERA";
    case RectMsg::STATUS_LOST:      return "LOST";
    }
    return "?";
}

// 墙钟时间 HH:MM:SS.mmm，与检测器日志对齐
static std::string wall_clock()
{
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    int ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm{};
    localtime_r(&t, &tm);
    std::ostringstream os;
    os << std::put_time(&tm, "%H:%M:%S") << '.' << std::setw(3) << std::setfill('0') << ms;
    return os.str();
}

// ============================================================
//  构造函数
// ============================================================
VisionPNG::VisionPNG() : Node("uav_vision_png")
{
    // ---- QoS（与 PX4 MiddleWare 一致，sensor_data 模式）----
    rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
    auto qos = rclcpp::QoS(
        rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

    // ---- 从参数服务器读取参数（允许 launch 文件覆盖）----
    this->declare_parameter("focal_length",      focal_length_);
    this->declare_parameter("image_width",        image_width_);
    this->declare_parameter("image_height",       image_height_);
    this->declare_parameter("N_png",              N_png_);
    this->declare_parameter("speed_cmd",          speed_cmd_);
    this->declare_parameter("max_accel",          max_accel_);
    this->declare_parameter("kv",                 kv_);
    this->declare_parameter("kz",                 kz_);
    this->declare_parameter("k1_yaw",             k1_yaw_);
    this->declare_parameter("k2_yaw",             k2_yaw_);
    this->declare_parameter("k_ey",               k_ey_);
    this->declare_parameter("standby_altitude",   standby_altitude_);
    this->declare_parameter("coast_thresh",       coast_thresh_);
    this->declare_parameter("lost_thresh",        lost_thresh_);
    this->declare_parameter("reach_radius",         (double)reach_radius_);
    this->declare_parameter("csv_path",           csv_path_);
    this->declare_parameter("log_dir",            std::string(""));
    this->declare_parameter("detect_timeout_s",   detect_timeout_s_);
    this->declare_parameter("target_width_m",     target_width_m_);
    this->declare_parameter("range_min_bbox_px",  range_min_bbox_px_);
    this->declare_parameter("pursuit_mix",        pursuit_mix_);
    this->declare_parameter("approach_below_deg", approach_below_deg_);
    this->declare_parameter("fov_guard_top_frac", fov_guard_top_frac_);
    this->declare_parameter("max_accel_lat",      max_accel_lat_);
    this->declare_parameter("max_jerk_lat",       max_jerk_lat_);
    this->declare_parameter("image_latency_s",    image_latency_s_);
    this->declare_parameter("fov_guard_decel_ms", fov_guard_decel_ms_);
    this->declare_parameter("below_blend_range_m", below_blend_range_m_);
    this->declare_parameter("below_final_range_m", below_final_range_m_);
    this->declare_parameter("los_perp_gain",      los_perp_gain_);
    this->declare_parameter("terminal_range_m",   terminal_range_m_);
    this->declare_parameter("terminal_margin_s",  terminal_margin_s_);
    this->declare_parameter("terminal_max_s",     terminal_max_s_);
    this->declare_parameter("target_vel_window_s", target_vel_window_s_);
    this->declare_parameter("max_target_speed",   max_target_speed_);
    this->declare_parameter("approach_range_m",   approach_range_m_);
    this->declare_parameter("approach_speed",     approach_speed_);
    this->declare_parameter("close_range_m",      close_range_m_);
    this->declare_parameter("max_accel_close",    max_accel_close_);
    this->declare_parameter("k1_yaw_close",       k1_yaw_close_);
    this->declare_parameter("search_yaw_rate",    search_yaw_rate_);
    this->declare_parameter("search_climb_speed", search_climb_speed_);
    this->declare_parameter("relock_confirm_frames", relock_confirm_frames_);
    this->declare_parameter("min_altitude",       min_altitude_);
    this->declare_parameter("start_agl_m",        start_agl_m_);
    this->declare_parameter("search_sector_deg",  search_sector_deg_);
    this->declare_parameter("search_scan_rate",   search_scan_rate_);
    this->declare_parameter("alt_floor_gain",     alt_floor_gain_);

    focal_length_      = this->get_parameter("focal_length").as_double();
    image_width_       = this->get_parameter("image_width").as_int();
    image_height_      = this->get_parameter("image_height").as_int();
    N_png_             = this->get_parameter("N_png").as_double();
    speed_cmd_         = this->get_parameter("speed_cmd").as_double();
    max_accel_         = this->get_parameter("max_accel").as_double();
    kv_                = this->get_parameter("kv").as_double();
    kz_                = this->get_parameter("kz").as_double();
    k1_yaw_            = this->get_parameter("k1_yaw").as_double();
    k2_yaw_            = this->get_parameter("k2_yaw").as_double();
    k_ey_              = this->get_parameter("k_ey").as_double();
    standby_altitude_  = this->get_parameter("standby_altitude").as_double();
    coast_thresh_      = this->get_parameter("coast_thresh").as_int();
    lost_thresh_       = this->get_parameter("lost_thresh").as_int();
    reach_radius_        = (float)this->get_parameter("reach_radius").as_double();
    csv_path_          = this->get_parameter("csv_path").as_string();
    log_dir_           = this->get_parameter("log_dir").as_string();
    detect_timeout_s_  = this->get_parameter("detect_timeout_s").as_double();
    target_width_m_     = this->get_parameter("target_width_m").as_double();
    range_min_bbox_px_  = (int)this->get_parameter("range_min_bbox_px").as_int();
    pursuit_mix_        = std::clamp(this->get_parameter("pursuit_mix").as_double(), 0.0, 1.0);
    approach_below_deg_ = this->get_parameter("approach_below_deg").as_double();
    fov_guard_top_frac_ = this->get_parameter("fov_guard_top_frac").as_double();
    max_accel_lat_      = this->get_parameter("max_accel_lat").as_double();
    max_jerk_lat_       = this->get_parameter("max_jerk_lat").as_double();
    image_latency_s_    = this->get_parameter("image_latency_s").as_double();
    fov_guard_decel_ms_ = this->get_parameter("fov_guard_decel_ms").as_double();
    below_blend_range_m_ = this->get_parameter("below_blend_range_m").as_double();
    below_final_range_m_ = this->get_parameter("below_final_range_m").as_double();
    los_perp_gain_      = this->get_parameter("los_perp_gain").as_double();
    terminal_range_m_   = this->get_parameter("terminal_range_m").as_double();
    terminal_margin_s_  = this->get_parameter("terminal_margin_s").as_double();
    terminal_max_s_     = this->get_parameter("terminal_max_s").as_double();
    target_vel_window_s_= this->get_parameter("target_vel_window_s").as_double();
    max_target_speed_   = this->get_parameter("max_target_speed").as_double();
    approach_range_m_   = this->get_parameter("approach_range_m").as_double();
    approach_speed_     = this->get_parameter("approach_speed").as_double();
    close_range_m_      = this->get_parameter("close_range_m").as_double();
    max_accel_close_    = this->get_parameter("max_accel_close").as_double();
    hold_speed_range_m_ = this->declare_parameter("hold_speed_range_m", hold_speed_range_m_);
    hold_speed_min_ms_  = this->declare_parameter("hold_speed_min_ms",  hold_speed_min_ms_);
    png_boost_range_m_  = this->declare_parameter("png_boost_range_m",  png_boost_range_m_);
    png_gain_boost_     = this->declare_parameter("png_gain_boost",     png_gain_boost_);
    max_jerk_lat_boost_ = this->declare_parameter("max_jerk_lat_boost", max_jerk_lat_boost_);
    png_lag_gain_       = this->declare_parameter("png_lag_gain",       png_lag_gain_);
    png_los_deadband_rad_ = this->declare_parameter("png_los_deadband_rad", png_los_deadband_rad_);
    png_los_tau_s_        = this->declare_parameter("png_los_tau_s",        png_los_tau_s_);
    png_mode_             = (int)this->declare_parameter("png_mode",        (int64_t)png_mode_);
    png_tau_v_s_          = this->declare_parameter("png_tau_v_s",          png_tau_v_s_);
    png_rate_tau_s_       = this->declare_parameter("png_rate_tau_s",       png_rate_tau_s_);
    png_rate_min_speed_   = this->declare_parameter("png_rate_min_speed",   png_rate_min_speed_);
    png_max_accel_        = this->declare_parameter("png_max_accel",        png_max_accel_);
    png_heading_err_max_deg_ = this->declare_parameter("png_heading_err_max_deg", png_heading_err_max_deg_);
    png_heading_err_gain_    = this->declare_parameter("png_heading_err_gain",    png_heading_err_gain_);
    png_lead_max_deg_     = this->declare_parameter("png_lead_max_deg",     png_lead_max_deg_);
    png_ct_gain_          = this->declare_parameter("png_ct_gain",          png_ct_gain_);
    png_ct_tau_s_         = this->declare_parameter("png_ct_tau_s",         png_ct_tau_s_);
    png2_lag_gain_        = this->declare_parameter("png2_lag_gain",        png2_lag_gain_);
    png_lead_reset_deg_   = this->declare_parameter("png_lead_reset_deg",   png_lead_reset_deg_);
    png_lead_decay_s_     = this->declare_parameter("png_lead_decay_s",     png_lead_decay_s_);
    png_apn_gain_         = this->declare_parameter("png_apn_gain",         png_apn_gain_);
    png_apn_tgo_max_s_    = this->declare_parameter("png_apn_tgo_max_s",    png_apn_tgo_max_s_);
    png_apn_max_acc_      = this->declare_parameter("png_apn_max_acc",      png_apn_max_acc_);
    target_state_max_range_m_ = this->declare_parameter("target_state_max_range_m", target_state_max_range_m_);
    target_state_source_  = (int)this->declare_parameter("target_state_source", (int64_t)target_state_source_);
    target_state_min_updates_ = (int)this->declare_parameter("target_state_min_updates",
                                                             (int64_t)target_state_min_updates_);
    target_state_max_age_s_   = this->declare_parameter("target_state_max_age_s", target_state_max_age_s_);
    target_state_vel_perp_only_ = this->declare_parameter("target_state_vel_perp_only", target_state_vel_perp_only_);
    k1_yaw_close_       = this->get_parameter("k1_yaw_close").as_double();
    search_yaw_rate_    = this->get_parameter("search_yaw_rate").as_double();
    search_climb_speed_ = this->get_parameter("search_climb_speed").as_double();
    relock_confirm_frames_ = std::max(1, (int)this->get_parameter("relock_confirm_frames").as_int());
    min_altitude_       = this->get_parameter("min_altitude").as_double();
    start_agl_m_        = this->get_parameter("start_agl_m").as_double();
    search_sector_deg_  = this->get_parameter("search_sector_deg").as_double();
    search_scan_rate_   = this->get_parameter("search_scan_rate").as_double();
    alt_floor_gain_     = this->get_parameter("alt_floor_gain").as_double();
    // Onboard operation on a real vehicle (see docs/RASPBERRY_PI.md)
    launch_on_detect_      = this->declare_parameter("launch_on_detect", launch_on_detect_);
    launch_confirm_frames_ = std::max(1, (int)this->declare_parameter("launch_confirm_frames",
                                                                      (int64_t)launch_confirm_frames_));
    no_target_rtl_s_       = this->declare_parameter("no_target_rtl_s", no_target_rtl_s_);
    no_target_action_      = this->declare_parameter("no_target_action", no_target_action_);
    if (no_target_action_ != "land" && no_target_action_ != "rtl") {
        RCLCPP_WARN(get_logger(), "no_target_action '%s' is not 'land' or 'rtl': using 'land'",
                    no_target_action_.c_str());
        no_target_action_ = "land";
    }
    abort_on_takeover_     = this->declare_parameter("abort_on_takeover", abort_on_takeover_);
    takeoff_hold_s_        = this->declare_parameter("takeoff_hold_s", takeoff_hold_s_);
    takeoff_timeout_s_     = this->declare_parameter("takeoff_timeout_s", takeoff_timeout_s_);
    takeoff_climb_speed_   = this->declare_parameter("takeoff_climb_speed", takeoff_climb_speed_);
    ground_z_              = (float)start_agl_m_;   // ground start: re-latched from the measured z in TAKE_OFF
    // Reject values that would put the setpoint on / under the ground or make TAKE_OFF end at once
    if (start_agl_m_ < 0.0) {
        RCLCPP_WARN(get_logger(), "start_agl_m=%.2f is negative: using 0 (ground start)", start_agl_m_);
        start_agl_m_ = 0.0;
        ground_z_ = 0.0f;
    }
    if (standby_altitude_ > -0.5) {   // NED z relative to the ground: negative = above it; 0.5 m is the TAKE_OFF band
        RCLCPP_ERROR(get_logger(),
            "standby_altitude=%.2f is not above -0.5 (NED z relative to the ground, negative = up; a positive "
            "value is below ground): using -1.5", standby_altitude_);
        standby_altitude_ = -1.5;
    }
    if (takeoff_hold_s_ < 0.0) takeoff_hold_s_ = 0.0;
    target_system_param_   = (int)this->declare_parameter("target_system", (int64_t)target_system_param_);
    if (target_system_param_ > 0) target_system_ = (uint8_t)target_system_param_;
    if (launch_on_detect_) state_ = VpngState::WAIT_TARGET;
    state_since_s_ = this->now().seconds();
    if (csv_path_.empty()) {
        csv_path_ = log_dir_.empty()
            ? default_log_path("uav_vision_png", "vpng_pursuit_stats.csv")
            : log_dir_ + "/vpng_pursuit_stats.csv";
    }
    if (log_dir_.empty())
        log_dir_ = std::filesystem::path(csv_path_).parent_path().string();
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(csv_path_).parent_path(), ec);
    std::filesystem::create_directories(log_dir_, ec);

    // ---- 任务日志 ----
    start_time_ = this->now();
    last_detect_rx_ = start_time_;
    lost_since_ = start_time_;
    events_log_.open(log_dir_ + "/mission_events.log", std::ios::out | std::ios::app);
    telemetry_csv_.open(log_dir_ + "/mission_telemetry.csv", std::ios::out);
    telemetry_csv_ << "t_s,state,det_status,det_score,"
                   << "pos_n,pos_e,alt_m,vel_n,vel_e,vel_d,speed_mps,"
                   << "cmd_mode,cmd_vn,cmd_ve,cmd_vd,cmd_speed_mps,cmd_yaw_rate,"
                   << "flown_total_m,flown_pursuit_m,target_dist_m,closing_speed_mps,"
                   << "bbox_x,bbox_y,bbox_w,bbox_h,ex_px,ey_px,lost_frames,"
                   << "range_est_m,tgt_vn_est,tgt_ve_est,tgt_vd_est,terminal,pitch_deg,roll_deg,tgt_src,he_angle_deg,he_active,lead_deg,w_mps,apn_deg,tgt_acc_ok,tgt_an,tgt_ae,tgt_ad\n";

    // ---- 相机→机体旋转矩阵（与 los_control.cpp 保持一致）----
    // 0 deg: Cx → By,  Cy → Bz,  Cz → Bx。camera_pitch_deg（上仰）：光轴 Cz = (cos u, 0, -sin u)，
    // Cy = (sin u, 0, cos u)（FRD，-z 向上），与 Poligon 相机 pitch_deg 同号
    camera_pitch_deg_ = this->declare_parameter("camera_pitch_deg", camera_pitch_deg_);
    yaw_ff_gain_  = this->declare_parameter("yaw_ff_gain", yaw_ff_gain_);
    yaw_ff_tau_s_ = this->declare_parameter("yaw_ff_tau_s", yaw_ff_tau_s_);
    yaw_rate_max_ = this->declare_parameter("yaw_rate_max", yaw_rate_max_);
    search_descend_speed_ = this->declare_parameter("search_descend_speed", search_descend_speed_);
    {
        const double u = camera_pitch_deg_ * M_PI / 180.0;
        R_c2b_ << 0, std::sin(u),  std::cos(u),
                  1, 0,            0,
                  0, std::cos(u), -std::sin(u);
    }

    // ============================================================
    //  发布者
    // ============================================================
    offboard_pub_ = create_publisher<OffboardControlMode>(
        "/px4_1/fmu/in/offboard_control_mode", 10);
    traj_pub_ = create_publisher<TrajectorySetpoint>(
        "/px4_1/fmu/in/trajectory_setpoint", 10);
    cmd_pub_ = create_publisher<VehicleCommand>(
        "/px4_1/fmu/in/vehicle_command", 10);
    data_pub_ = create_publisher<DataMsg>("/vpng_data", 10);

    // ============================================================
    //  订阅者 —— 导引专用
    // ============================================================

    // 视觉检测结果（核心输入）
    detect_sub_ = create_subscription<RectMsg>(
        "/camera_detect_result", 10,
        [this](const RectMsg::UniquePtr msg) {
            // 只有 LOCKED（本帧有检测匹配）的 bbox 可用于导引。LOST 状态的 bbox 是检测器 Kalman 的
            // 纯预测：实测其速度可发散到 -4181 px/s，bbox 几帧内飞出画面（y=-2500），PNG 跟着它俯冲。
            // 中心在画面外的 bbox 同样丢弃
            const double bcx = msg->x + msg->width / 2.0, bcy = msg->y + msg->height / 2.0;
            const bool bbox_ok = msg->width > 0 && msg->status == RectMsg::STATUS_LOCKED &&
                                 bcx >= 0.0 && bcx < image_width_ && bcy >= 0.0 && bcy < image_height_;
            detect_x_ = msg->x;
            detect_y_ = msg->y;
            detect_w_ = bbox_ok ? msg->width : -1;
            detect_h_ = msg->height;
            detect_fresh_ = true;
            detect_score_ = msg->score;
            last_detect_rx_ = this->now();
            {
                const double stamp = rclcpp::Time(msg->header.stamp, RCL_ROS_TIME).seconds();
                const double rx = last_detect_rx_.seconds();
                // 未填时间戳或时钟不一致 → 退回接收时刻
                // 图像头时间戳是到达时刻（采集 + 链路延迟），姿态取采集时刻：减去 image_latency_s。
                // 220 deg/s 滚转时 17 ms 偏差 ≈ 3.7 deg ≈ 40 px（run 20261101_084355）
                detect_stamp_s_ = ((stamp > 0.0 && std::abs(rx - stamp) < 0.5) ? stamp : rx) - image_latency_s_;
            }
            detect_rx_ok_ = true;
            // The detector republishes its latest result at 60 Hz; on a slow board (Raspberry Pi CPU,
            // a few detector fps) one image arrives 5-20 times. Lock confirmation and the target
            // estimate must count images, not messages
            const double raw_stamp = rclcpp::Time(msg->header.stamp, RCL_ROS_TIME).seconds();
            const bool new_frame = raw_stamp != last_det_stamp_ || msg->status == RectMsg::STATUS_NO_CAMERA;
            last_det_stamp_ = raw_stamp;

            if (msg->status != detect_status_) {
                // SEARCHING <-> CANDIDATE 的细节见 detector_events.log，这里只记锁定/相机相关变化
                const auto involves = [&](uint8_t s) { return msg->status == s || detect_status_ == s; };
                if (involves(RectMsg::STATUS_LOCKED) || involves(RectMsg::STATUS_NO_CAMERA)) {
                    std::ostringstream os;
                    os << "detector: " << det_status_name(detect_status_) << " -> "
                       << det_status_name(msg->status) << " (score=" << std::fixed
                       << std::setprecision(2) << msg->score << ")";
                    log_event(os.str(), msg->status == RectMsg::STATUS_NO_CAMERA);
                }
                detect_status_ = msg->status;
            }
            if (msg->status != RectMsg::STATUS_LOCKED) lock_streak_ = 0;
            else if (new_frame) lock_streak_++;
            const bool lock_confirmed = lock_streak_ >= relock_confirm_frames_;

            // 只有检测器确认锁定（LOCKED）时 bbox 才有效
            if (!bbox_ok) {
                if (lost_frames_ == 0) lost_since_ = this->now();
                lost_frames_++;
            } else {
                if (lost_frames_ > 0 && state_ == VpngState::PURSUIT) {
                    std::ostringstream os;
                    os << "target visible again after " << lost_frames_ << " lost frames ("
                       << std::fixed << std::setprecision(2)
                       << (this->now() - lost_since_).seconds() << "s)";
                    log_event(os.str());
                }
                lost_frames_ = 0;
                last_lock_w_ = msg->width;
                if (new_frame) update_target_estimate();
                // 检测有效：若正在 SEARCHING，切换到追踪
                if (state_ == VpngState::SEARCHING && lock_confirmed) {
                    std::ostringstream os;
                    os << "TARGET LOCKED -> PURSUIT START: bbox=[" << msg->x << "," << msg->y << ","
                       << msg->width << "x" << msg->height << "] speed_limit=" << speed_cmd_ << " m/s"
                       << " (" << lock_streak_ << " consecutive LOCKED frames)";
                    if (target_pos_ok_ && lc_stats_init_)
                        os << std::fixed << std::setprecision(2)
                           << " true_dist=" << (target_pos_stats_ - self_pos_stats_).norm() << " m"
                           << " own_alt=" << -self_pos_stats_(2) << " m"
                           << " target_alt=" << -target_pos_stats_(2) << " m (GPS)";
                    set_state(VpngState::PURSUIT, os.str());
                }
                // 若目标重新出现（从 TRACK_LOST 恢复）
                if (state_ == VpngState::TRACK_LOST && lock_confirmed) {
                    png_initialized_ = false;  // 重新初始化 PNG
                    std::ostringstream os;
                    os << "target re-locked (" << lock_streak_ << " consecutive LOCKED frames, bbox_w="
                       << msg->width << "px), pursuit resumed";
                    set_state(VpngState::PURSUIT, os.str());
                }
            }

            // 记录检测时间戳（ms）
            auto now = std::chrono::system_clock::now();
            detect_timestamp_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()).count();
        });

    // Detector TargetKF3D state; consumed in update_target_estimate() (same single-threaded executor)
    target_state_sub_ = create_subscription<TargetStateMsg>(
        "/target_state", 10,
        [this](const TargetStateMsg::UniquePtr msg) {
            target_state_ = *msg;
            target_state_rx_ = true;
        });

    // 自身姿态（四元数 → 欧拉角）
    odometry_sub_ = create_subscription<VehicleOdometry>(
        "/px4_1/fmu/out/vehicle_odometry", qos,
        [this](const VehicleOdometry::SharedPtr msg) {
            double q0 = msg->q[0], q1 = msg->q[1];
            double q2 = msg->q[2], q3 = msg->q[3];
            roll_  = std::atan2(2*(q0*q1 + q2*q3), 1 - 2*(q1*q1 + q2*q2));
            pitch_ = std::asin (2*(q0*q2 - q3*q1));
            yaw_   = std::atan2(2*(q0*q3 + q1*q2), 1 - 2*(q2*q2 + q3*q3));
            odom_rx_ = true;
            last_odom_s_ = this->now().seconds();

            const double t = this->now().seconds();
            pose_hist_.push_back({t, roll_, pitch_, yaw_,
                                  Eigen::Vector3d(local_x_, local_y_, local_z_)});
            while (!pose_hist_.empty() && t - pose_hist_.front().t > 1.0) pose_hist_.pop_front();
        });

    // 自身速度与本地高度
    local_pos_sub_ = create_subscription<VehicleLocalPosition>(
        "/px4_1/fmu/out/vehicle_local_position", qos,
        [this](const VehicleLocalPosition::SharedPtr msg) {
            vx_ = msg->vx;
            vy_ = msg->vy;
            vz_ = msg->vz;
            local_x_ = msg->x;
            local_y_ = msg->y;
            local_z_ = msg->z;
            if (msg->xy_valid && msg->z_valid) {
                local_pos_rx_ = true;
                last_local_pos_s_ = this->now().seconds();
            }

            // 路程积分（仅日志）；单步 > 2 m 视为 EKF 重置，跳过
            if (msg->xy_valid && msg->z_valid) {
                Eigen::Vector3f p(msg->x, msg->y, msg->z);
                if (mission_.pos_init) {
                    const double step = (p - mission_.last_pos).norm();
                    if (step < 2.0) {
                        mission_.flown_total_m += step;
                        // 只统计接触前；接触后仿真器的碰撞响应可能把机体弹飞（曾实测 40 m/s），不计入
                        if (state_ == VpngState::PURSUIT && !stats_.contact_recorded)
                            mission_.flown_pursuit_m += step;
                    }
                }
                mission_.last_pos = p;
                mission_.pos_init = true;
            }
        });

    // 飞行状态（判断 Offboard）
    status_sub_ = create_subscription<VehicleStatus>(
        "/px4_1/fmu/out/vehicle_status_v1", qos,   // PX4 v1.16 发布的是 vehicle_status_v1
        [this](const VehicleStatus::SharedPtr msg) {
            const bool off = msg->nav_state == msg->NAVIGATION_STATE_OFFBOARD;
            const bool arm = msg->arming_state == msg->ARMING_STATE_ARMED;
            if (target_system_param_ <= 0 && msg->system_id != 0 && target_system_ != msg->system_id) {
                target_system_ = msg->system_id;
                log_event("PX4 system id " + std::to_string(target_system_) + " (vehicle_command target)");
            }
            preflight_ok_ = msg->pre_flight_checks_pass;
            status_rx_ = true;
            last_status_s_ = this->now().seconds();
            if (off && arm) offboard_engaged_ = true;
            // The pilot switched mode / hit the kill switch, or PX4 entered a failsafe: never fight it by
            // re-arming or forcing offboard again
            if (abort_on_takeover_ && offboard_engaged_ && (!off || !arm) &&
                state_ != VpngState::ABORTED && state_ != VpngState::WAIT_TARGET) {
                std::ostringstream os;
                os << "PX4 left offboard control (nav_state=" << (int)msg->nav_state << " armed=" << arm
                   << (msg->failsafe ? " failsafe" : "") << "): pilot / failsafe has the vehicle";
                abort_guidance(os.str());
            }
            offboard_active_ = off;
            armed_ = arm;
        });

    // 悬停推力估计（判断起飞完成）
    hover_sub_ = create_subscription<HoverThrustEstimate>(
        "/px4_1/fmu/out/hover_thrust_estimate", qos,
        [this](const HoverThrustEstimate::SharedPtr msg) {
            if (msg->hover_thrust_var < 0.0025f) {
                hover_thrust_    = msg->hover_thrust;
                hover_thrust_ok_ = true;
            }
        });

    // ============================================================
    //  订阅者 —— 纯统计用（导引算法严禁使用这些数据）
    // ============================================================

    // 自身 GPS → 建立统计坐标系
    self_gps_sub_ = create_subscription<SensorGps>(
        "/px4_1/fmu/out/vehicle_gps_position", qos,
        [this](const SensorGps::SharedPtr msg) {
            if (!lc_stats_init_) {
                // 以首帧 GPS 作为 LocalCartesian 原点（仅统计用）
                lc_stats_ = GeographicLib::LocalCartesian(
                    msg->latitude_deg,
                    msg->longitude_deg,
                    msg->altitude_msl_m);
                lc_stats_init_ = true;
                RCLCPP_INFO(get_logger(),
                    "[统计] 坐标系原点初始化: lat=%.7f lon=%.7f",
                    msg->latitude_deg, msg->longitude_deg);
            }
            // 更新自身位置（ENU → NED）
            double e, n, u;
            lc_stats_.Forward(msg->latitude_deg, msg->longitude_deg,
                              msg->altitude_msl_m, e, n, u);
            self_pos_stats_ = {(float)n, (float)e, (float)(-u)};
        });

    // 目标 GPS（px4_2，仅供统计！导引算法不得使用）
    target_gps_sub_ = create_subscription<SensorGps>(
        "/px4_2/fmu/out/vehicle_gps_position", qos,
        [this](const SensorGps::SharedPtr msg) {
            if (!lc_stats_init_) return;
            double e, n, u;
            lc_stats_.Forward(msg->latitude_deg, msg->longitude_deg,
                              msg->altitude_msl_m, e, n, u);
            target_pos_stats_  = {(float)n, (float)e, (float)(-u)};
            target_pos_ok_    = true;
            mission_.dist = (target_pos_stats_ - self_pos_stats_).norm();  // 日志用
        });

    // ============================================================
    //  定时器
    // ============================================================
    // 200 Hz 主控制循环（心跳 + 状态机调度）
    timer_control_ = create_wall_timer(
        std::chrono::microseconds(5000),
        std::bind(&VisionPNG::control_loop, this));

    // 20 Hz 视觉 PNG LOS 计算
    timer_png_ = create_wall_timer(
        std::chrono::milliseconds(25),
        std::bind(&VisionPNG::png_calculate, this));

    // 10 Hz 任务遥测 + 每秒进度
    timer_log_ = create_wall_timer(
        std::chrono::milliseconds(100),
        [this]() {
            write_telemetry();
            if (++progress_tick_ % 10 == 0 && state_ == VpngState::PURSUIT) log_progress();
        });

    std::ostringstream os;
    os << "guidance node started | speed=" << speed_cmd_ << " m/s kv=" << kv_ << " kz=" << kz_
       << " standby_alt=" << -standby_altitude_ << " m AGL (start " << start_agl_m_ << " m AGL)"
       << " search sector=" << search_sector_deg_ << " deg at " << search_scan_rate_ << " rad/s"
       << " terminal: range<" << terminal_range_m_
       << " m (target_width=" << target_width_m_ << " m) max " << terminal_max_s_
       << " s approach: " << approach_speed_ << " m/s below " << approach_range_m_ << " m"
       << " close (<" << close_range_m_ << " m): max_accel=" << max_accel_close_ << " k1_yaw=" << k1_yaw_close_
       << " | pursuit_mix=" << pursuit_mix_ << " approach_below=" << approach_below_deg_ << " deg ("
       << below_blend_range_m_ << " -> " << below_final_range_m_ << " m) fov_guard_top=" << fov_guard_top_frac_ << " max_accel_lat=" << max_accel_lat_ << " max_jerk_lat=" << max_jerk_lat_
       << " image_latency=" << image_latency_s_
       << " yaw: ff=" << yaw_ff_gain_ << " tau=" << yaw_ff_tau_s_ << " s max=" << yaw_rate_max_ << " rad/s"

       << " | GPS reach_radius=" << reach_radius_ << " m (stats only) | logs: " << log_dir_;
    log_event(os.str());
    const std::string alt = std::to_string(-standby_altitude_).substr(0, 4) + " m AGL";
    if (launch_on_detect_)
        log_event("WAIT_TARGET: on the ground, nothing commanded until the detector confirms a target ("
                  + std::to_string(launch_confirm_frames_) + " LOCKED images), then arm and climb to " + alt
                  + (no_target_rtl_s_ > 0.0 ? ", " + no_target_action_ + " after " + std::to_string((int)no_target_rtl_s_) + " s without target"
                                            : std::string()));
    else
        log_event("TAKE_OFF: arming and " + std::string(start_agl_m_ > 0.0 ? "holding" : "climbing to") + " " + alt);
}

// ============================================================
//  任务日志
// ============================================================
void VisionPNG::log_event(const std::string& text, bool warn)
{
    const double t = (this->now() - start_time_).seconds();
    if (events_log_.is_open()) {
        events_log_ << "[" << wall_clock() << "] [T+" << std::fixed << std::setprecision(3)
                    << std::setw(8) << t << "s] [" << std::setw(10) << state_name(state_) << "] "
                    << text << std::endl;
    }
    if (warn) RCLCPP_WARN(get_logger(), "%s", text.c_str());
    else      RCLCPP_INFO(get_logger(), "%s", text.c_str());
}

void VisionPNG::set_state(VpngState next, const std::string& reason)
{
    if (next == state_) return;
    std::string text = std::string(state_name(state_)) + " -> " + state_name(next) + " | " + reason;
    const double t = (this->now() - start_time_).seconds();
    if (next == VpngState::PURSUIT) {
        hold_speed_ms_ = -1.0;   // each new pursuit latches its own hold speed
        mission_.lock_count++;
        if (mission_.t_lock < 0) {
            mission_.t_lock = t;
            mission_.pursuit_start_dist = mission_.dist;
        }
    }
    if (next == VpngState::TRACK_LOST) mission_.lost_count++;
    log_event(text, next == VpngState::TRACK_LOST || next == VpngState::ABORTED);
    if (next == VpngState::TAKE_OFF) {
        takeoff_xy_init_ = false;
        takeoff_counter_ = 0;
        takeoff_alt_ok_since_ = -1.0;
    }
    state_ = next;
    state_since_s_ = this->now().seconds();
}

void VisionPNG::abort_guidance(const std::string& reason)
{
    set_state(VpngState::ABORTED, reason + " -> guidance stopped, no further commands (restart the node to fly again)");
}

// SEARCHING / TRACK_LOST longer than no_target_rtl_s: hand the vehicle to PX4 (no_target_action: land in
// place, or return-to-launch)
bool VisionPNG::no_target_timeout()
{
    if (no_target_rtl_s_ <= 0.0) return false;
    const double in_state = this->now().seconds() - state_since_s_;
    if (in_state < no_target_rtl_s_) return false;
    const bool land = no_target_action_ == "land";
    publish_vehicle_command(land ? VehicleCommand::VEHICLE_CMD_NAV_LAND
                                 : VehicleCommand::VEHICLE_CMD_NAV_RETURN_TO_LAUNCH);
    std::ostringstream os;
    os << std::fixed << std::setprecision(1) << "no target for " << in_state << " s (no_target_rtl_s="
       << no_target_rtl_s_ << "): " << (land ? "LAND" : "RTL") << " commanded";
    abort_guidance(os.str());
    return true;
}

// launch_on_detect: the vehicle stays on the ground (nothing is published, PX4 keeps its own mode) until
// the detector confirms a target; then TAKE_OFF arms, switches to offboard and climbs in place
void VisionPNG::handle_wait_target()
{
    const bool confirmed = detect_status_ == RectMsg::STATUS_LOCKED && lock_streak_ >= launch_confirm_frames_;
    if (!confirmed) {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 3000,
            "[WAIT_TARGET] on the ground, waiting for a target: detector %s, PX4 %s%s",
            det_status_name(detect_status_), status_rx_ ? "connected" : "NOT CONNECTED",
            status_rx_ && !preflight_ok_ && !armed_ ? " (preflight checks failing)" : "");
        return;
    }
    if (!status_rx_ || !local_pos_rx_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[WAIT_TARGET] target confirmed but no PX4 %s yet: not launching",
            !status_rx_ ? "vehicle_status" : "local position");
        return;
    }
    if (!armed_ && !preflight_ok_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[WAIT_TARGET] target confirmed but PX4 preflight checks fail: cannot arm (check QGC / pre_flight_checks)");
        return;
    }
    std::ostringstream os;
    os << "target confirmed on the ground (" << lock_streak_ << " LOCKED frames, bbox_w=" << detect_w_
       << " px): LAUNCH -> arm, offboard, climb to " << -standby_altitude_ << " m AGL";
    set_state(VpngState::TAKE_OFF, os.str());
}

void VisionPNG::write_telemetry()
{
    if (!telemetry_csv_.is_open()) return;
    const double t = (this->now() - start_time_).seconds();
    const double speed = std::sqrt(vx_*vx_ + vy_*vy_ + vz_*vz_);
    const double cmd_speed = cmd_mode_ == "velocity"
        ? std::sqrt(cmd_vx_*cmd_vx_ + cmd_vy_*cmd_vy_ + cmd_vz_*cmd_vz_) : 0.0;
    if (state_ == VpngState::PURSUIT && !stats_.contact_recorded) {
        mission_.max_speed = std::max(mission_.max_speed, speed);
        mission_.speed_sum += speed;
        mission_.speed_samples++;
    }

    telemetry_csv_ << std::fixed << std::setprecision(3) << t << ","
                   << state_name(state_) << "," << det_status_name(detect_status_) << ","
                   << detect_score_ << ","
                   << local_x_ << "," << local_y_ << "," << agl() << ","
                   << vx_ << "," << vy_ << "," << vz_ << "," << speed << ","
                   << cmd_mode_ << ",";
    if (cmd_mode_ == "velocity")
        telemetry_csv_ << cmd_vx_ << "," << cmd_vy_ << "," << cmd_vz_ << "," << cmd_speed << "," << cmd_yaw_rate_ << ",";
    else
        telemetry_csv_ << ",,,,,";
    telemetry_csv_ << mission_.flown_total_m << "," << mission_.flown_pursuit_m << ","
                   << mission_.dist << "," << mission_.closing_speed << ","
                   << detect_x_ << "," << detect_y_ << "," << detect_w_ << "," << detect_h_ << ","
                   << ex_ << "," << ey_ << "," << lost_frames_ << ","
                   << range_est_ << "," << tgt_vel_est_(0) << "," << tgt_vel_est_(1) << ","
                   << tgt_vel_est_(2) << "," << (terminal_active_ ? 1 : 0) << ","
                   << pitch_ * 180.0 / M_PI << "," << roll_ * 180.0 / M_PI << "," << tgt_src_ << ","
                   << he_angle_deg_ << "," << (he_active_ ? 1 : 0) << "," << lead_deg_ << "," << png_w_.norm() << "," << apn_deg_ << ","
                   << (tgt_acc_ok_ ? 1 : 0) << "," << tgt_acc_est_(0) << "," << tgt_acc_est_(1) << "," << tgt_acc_est_(2) << "\n";
    telemetry_csv_.flush();
}

void VisionPNG::log_progress()
{
    const double speed = std::sqrt(vx_*vx_ + vy_*vy_ + vz_*vz_);
    const double cmd_speed = std::sqrt(cmd_vx_*cmd_vx_ + cmd_vy_*cmd_vy_ + cmd_vz_*cmd_vz_);
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "pursuit: speed=" << speed << " m/s (cmd " << cmd_speed << ")"
       << " alt=" << agl() << " m"
       << " flown=" << mission_.flown_pursuit_m << " m"
       << " target_dist=" << mission_.dist << " m"
       << " closing=" << mission_.closing_speed << " m/s"
       << " bbox_w=" << detect_w_ << "px"
       << (lost_frames_ > 0 ? " [TARGET NOT VISIBLE, coasting]" : "");
    log_event(os.str());
}

void VisionPNG::log_summary()
{
    if (mission_.summary_written) return;
    mission_.summary_written = true;
    const double t = (this->now() - start_time_).seconds();
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << "===== MISSION SUMMARY =====\n"
       << "  result (GPS, approx) : "
       << (stats_.contact_recorded ? "WITHIN reach_radius" : "NOT WITHIN reach_radius") << "\n"
       << "  final state          : " << state_name(state_) << "\n"
       << "  mission time         : " << t << " s\n"
       << "  takeoff done at      : " << mission_.t_takeoff_done << " s\n"
       << "  first lock at        : " << mission_.t_lock << " s\n";
    if (stats_.contact_recorded)
        os << "  reach_radius at      : " << mission_.t_contact << " s ("
           << mission_.t_contact - mission_.t_lock << " s after lock)\n";
    os << "  distance at lock     : " << mission_.pursuit_start_dist << " m\n"
       << "  closest approach     : " << (stats_.min_distance < 1e8 ? stats_.min_distance : -1.0) << " m\n"
       << "  flown total          : " << mission_.flown_total_m << " m\n"
       << "  flown during pursuit : " << mission_.flown_pursuit_m << " m (lock -> contact)\n"
       << "  max speed (pursuit)  : " << mission_.max_speed << " m/s (before contact)\n"
       << "  avg speed (pursuit)  : "
       << (mission_.speed_samples ? mission_.speed_sum / mission_.speed_samples : 0.0) << " m/s\n"
       << "  locks / losses       : " << mission_.lock_count << " / " << mission_.lost_count;
    log_event(os.str());
}

// ============================================================
//  析构函数 —— 关闭 CSV 文件
// ============================================================
VisionPNG::~VisionPNG()
{
    log_summary();
    log_event("guidance node stopped");
    if (csv_file_.is_open()) {
        // 写入摘要行
        csv_file_ << "\n# ========== 统计摘要 ==========\n";
        csv_file_ << "# 总检测帧数,"    << stats_.total_detect_frames << "\n";
        csv_file_ << "# 累计丢失帧数,"  << stats_.lost_frames_total   << "\n";
        csv_file_ << "# 最近接距离(m)," << stats_.min_distance         << "\n";
        if (stats_.contact_recorded) {
            csv_file_ << "# 接触时刻(s)," << stats_.contact_time << "\n";
        }
        csv_file_.close();
        RCLCPP_INFO(get_logger(), "[统计] CSV 已保存至: %s", csv_path_.c_str());
    }
    std::cout << "VisionPNG 节点已退出" << std::endl;
}

// ============================================================
//  200 Hz 主控制循环
// ============================================================
void VisionPNG::control_loop()
{
    auto now = std::chrono::system_clock::now();
    control_timestamp_ = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count();
    time_diff_ = control_timestamp_ - detect_timestamp_;

    // 检测器停止发布（节点崩溃 / 卡死）：不能沿用最后一个 bbox，按丢失处理
    if (detect_rx_ok_ && (this->now() - last_detect_rx_).seconds() > detect_timeout_s_) {
        if (detect_w_ != -1 || detect_status_ != RectMsg::STATUS_NO_CAMERA) {
            log_event("detector silent for > detect_timeout_s, treating target as lost", true);
            if (lost_frames_ == 0) lost_since_ = this->now();
            detect_w_ = -1;
            detect_status_ = RectMsg::STATUS_NO_CAMERA;
            // The streak belongs to the pre-silence run of images: without this reset the first LOCKED
            // image after the detector resumes would extend it and confirm a lock (or launch from the
            // ground in WAIT_TARGET) on a single frame
            lock_streak_ = 0;
        }
        lost_frames_ = std::max(lost_frames_ + 1, coast_thresh_);
    }

    switch (state_) {
    case VpngState::TAKE_OFF:    handle_takeoff();    break;
    case VpngState::SEARCHING:   handle_searching();  break;
    case VpngState::PURSUIT:   handle_pursuit();  break;
    case VpngState::TRACK_LOST:  handle_track_lost(); break;
    case VpngState::WAIT_TARGET: handle_wait_target(); break;
    case VpngState::ABORTED:     break;   // pilot / PX4 in control: publish nothing
    }
}

// ============================================================
//  20 Hz  视觉 PNG LOS 计算
//  严格参考 los_control.cpp 中的 LOS_calculate()
//  输入：像素坐标 detect_x_, detect_y_, detect_w_, detect_h_
//  输出：d_v_angle_v_, d_v_angle_z_（期望速度角度）
// ============================================================
void VisionPNG::png_calculate()
{
    // 只有在追踪阶段且目标有效时才更新
    if (state_ != VpngState::PURSUIT) return;
    if (detect_w_ == -1) return;  // 目标丢失，不更新

    // ---------- Step 1: 计算像素误差（相对图像中心）----------
    double cx = image_width_  / 2.0;
    double cy = image_height_ / 2.0;
    // bbox 中心
    ex_ = (detect_x_ + detect_w_ / 2.0) - cx;
    ey_ = (detect_y_ + detect_h_ / 2.0) - cy;

    // ---------- Step 2-3: 相机系 LOS → 机体系 → NED 系 ----------
    // 用图像时刻的姿态：机体俯仰 15-20 deg/s 时，检测延迟 50 ms 即 ~1 deg LOS 误差
    PoseSample ps_img;
    Eigen::Vector3d Nt_ned = pose_at(detect_stamp_s_, ps_img)
        ? los_ned(ex_, ey_, ps_img.roll, ps_img.pitch, ps_img.yaw)
        : los_ned(ex_, ey_);

    // 检测是否与上一帧完全相同（重复帧，跳过更新）
    if (Nt_ned == last_LOS_vec_) return;
    last_LOS_vec_ = Nt_ned;
    LOS_vec_      = Nt_ned;

    // ---------- Step 4: 计算 LOS 角度 ----------
    double rxy = std::sqrt(Nt_ned(0)*Nt_ned(0) + Nt_ned(1)*Nt_ned(1));
    LOS_angle_v_ = std::atan2(Nt_ned(2), rxy);       // 仰角（NED Down 为正）
    LOS_angle_z_ = std::atan2(Nt_ned(0), Nt_ned(1)); // 方位角（北=0，顺时针）

    // ---------- Step 4b: LOS 角低通（PNG 每帧更新，单帧检测噪声 × N 直接进入航向指令）----------
    {
        const double t = detect_stamp_s_;
        if (!png_initialized_ || los_f_t_ < 0.0 || t <= los_f_t_ || t - los_f_t_ > 0.3 || png_los_tau_s_ <= 0.0) {
            los_f_v_ = LOS_angle_v_;
            los_f_z_ = LOS_angle_z_;
        } else {
            const double a = (t - los_f_t_) / (png_los_tau_s_ + (t - los_f_t_));
            los_f_v_ += a * (LOS_angle_v_ - los_f_v_);
            los_f_z_ += a * std::remainder(LOS_angle_z_ - los_f_z_, 2.0 * M_PI);
            los_f_z_ = std::remainder(los_f_z_, 2.0 * M_PI);
        }
        los_f_t_ = t;
    }

    // ---------- Step 5: PNG 角度更新 ----------
    // 仅首次进入时初始化，用 LOS 方向作为初始速度方向
    // 注意：不再用 |V|<1 重置，避免加速阶段反复重置导致振荡
    Eigen::Vector3d Vt(vx_, vy_, vz_);
    if (!png_initialized_) {
        d_v_angle_v_      = LOS_angle_v_;
        d_v_angle_z_      = LOS_angle_z_;
        last_LOS_angle_v_ = los_f_v_;
        last_LOS_angle_z_ = los_f_z_;
        last_v_angle_v_   = LOS_angle_v_;  // 用 LOS 而非实测速度，避免起飞残余污染
        last_v_angle_z_   = LOS_angle_z_;
        los_u_t_          = -1.0;          // rate PN: restart the LOS-rate estimate
        los_omega_.setZero();
        png_w_.setZero();
        png_a_cmd_.setZero();
        png_initialized_  = true;
        RCLCPP_INFO(get_logger(),
            "[PNG 初始化] LOS(v=%.3f z=%.3f) |V|=%.2f",
            LOS_angle_v_, LOS_angle_z_, Vt.norm());
        return;
    }

    double diff_LOS_v = los_f_v_ - last_LOS_angle_v_;
    double diff_LOS_z = los_f_z_ - last_LOS_angle_z_;

    // 处理 ±π 穿越（方位角）
    while (diff_LOS_z >  M_PI) diff_LOS_z -= 2.0 * M_PI;
    while (diff_LOS_z < -M_PI) diff_LOS_z += 2.0 * M_PI;
    while (diff_LOS_v >  M_PI) diff_LOS_v -= 2.0 * M_PI;
    while (diff_LOS_v < -M_PI) diff_LOS_v += 2.0 * M_PI;

    // 原来 LOS 变化 > 0.02 rad 才更新（los_control.cpp）：航向阶梯式 4.6 deg 跳变，1.3 s 不修正，
    // 34 m/s 时 ZEM 1 -> 4 m（run 20261101_204542）。现在 png_los_deadband_rad（默认 0 = 每帧更新）
    if (std::abs(diff_LOS_v) > png_los_deadband_rad_ || std::abs(diff_LOS_z) > png_los_deadband_rad_) {
        // 用「上一帧的期望速度角」作为 PNG 基准（固定参考，不跟随实测速度）
        // 这样可以避免大机动时实测速度滞后导致的 PNG 发散
        // PNG 核心公式（与 los_control.cpp 完全一致）
        const double gb = in_boost() ? png_gain_boost_ : 1.0;
        d_v_angle_v_ = gb * kv_ * diff_LOS_v + last_v_angle_v_;
        d_v_angle_z_ = gb * kz_ * diff_LOS_z + last_v_angle_z_;

        // 限制仰角范围（±45°），防止仰角过大导致无人机猛冲高空
        d_v_angle_v_ = std::max(-M_PI/4.0, std::min(M_PI/4.0, d_v_angle_v_));

        // 更新 last_v_angle 为本次期望值（迭代更新）
        last_v_angle_v_ = d_v_angle_v_;
        last_v_angle_z_ = d_v_angle_z_;

        last_LOS_angle_v_ = los_f_v_;
        last_LOS_angle_z_ = los_f_z_;

        RCLCPP_DEBUG(get_logger(),
            "[PNG] ex=%.1f ey=%.1f | LOS(v=%.3f z=%.3f) | dLOS(v=%.3f z=%.3f) | dV(v=%.3f z=%.3f)",
            ex_, ey_,
            LOS_angle_v_, LOS_angle_z_,
            diff_LOS_v, diff_LOS_z,
            d_v_angle_v_, d_v_angle_z_);
    }

    // ---------- Step 5b: rate PN anchored on the actual velocity (png_mode 1) ----------
    // Overrides the angle integral above: a = N * Vc * (Omega x u), direction = v_act + a * tau.
    // A lagging pursuer no longer accumulates heading error: the command is rebuilt from the actual
    // velocity every frame, PN only asks for the lateral acceleration the LOS rate needs.
    Eigen::Vector3d u_los(std::cos(los_f_v_) * std::sin(los_f_z_),
                          std::cos(los_f_v_) * std::cos(los_f_z_),
                          std::sin(los_f_v_));   // N, E, D (same convention as vx/vy/vz_cmd)
    double frame_dt = 0.0;
    if (png_mode_ >= 1) {
        const Eigen::Vector3d& u = u_los;
        const double t = detect_stamp_s_;
        if (los_u_t_ >= 0.0 && t > los_u_t_ && t - los_u_t_ < 0.3) {
            const double dt = t - los_u_t_;
            const Eigen::Vector3d w = los_u_prev_.cross(u) / dt;
            const double a = dt / (png_rate_tau_s_ + dt);
            los_omega_ += a * (w - los_omega_);
            frame_dt = dt;
        } else {
            los_omega_.setZero();
            png_w_.setZero();
        }
        los_u_prev_ = u;
        los_u_t_ = t;
    }

    // ---------- Step 5c: LOS-anchored PN (png_mode 2) ----------
    // Mode 1 rebuilt the command from the ACTUAL velocity every frame: the takeoff/acceleration climb
    // stayed in the base and reinforced itself (run 20261101_215513: vel_d -12 m/s, velocity 55 deg off the
    // LOS 2 s into PURSUIT, drone at 35 m alt vs target 12 m). Here the direction is anchored on the LOS:
    // dir = sqrt(1-|l|^2) u + l, lead l (perp to u, |l| = sin(lead)).
    //
    // The state is not the lead ANGLE but w = the target velocity perpendicular to the LOS (3D, m/s), the
    // collision-triangle lead being l = w / V for ANY target direction (along-LOS motion only changes t_go).
    // An angle state kept 11.9 deg while the pursuer accelerated 20 -> 45 m/s although 6.9 -> 4.6 deg was
    // needed: the pursuer overshot the collision course found at 31 m (ZEM 0.44 m) and missed by 4.6 m
    // (run 20261101_221916 pass 1). With w the lead shrinks as 1/V by itself.
    //  - PN:     dw = (N-1) V (Omega x u) dt   (= d(lead) = (N-1) dLOS at constant V: classic PN)
    //  - fusion: w is pulled towards the estimated v_t,perp (png_ct_gain / png_ct_tau_s), NOT added to it
    //            (adding double-counted the lead: 3 -> 15 deg jump at 30 m, run 20261101_220240)
    //  - APN:    target acceleration (detector Singer KF3D) moves the intercept point by a t_go^2 / 2:
    //            extra lead png_apn_gain * a_perp * t_go / (2 V)
    // The actual velocity lag is handled separately in handle_pursuit (png2_lag_gain).
    if (png_mode_ == 2) {
        const Eigen::Vector3d& u = u_los;
        png_w_ -= png_w_.dot(u) * u;
        const double vn = Vt.norm();
        const double vl = std::max(vn, png_rate_min_speed_);
        he_angle_deg_ = vn > 0.5 ? std::acos(std::clamp(Vt.normalized().dot(u), -1.0, 1.0)) * 180.0 / M_PI : 0.0;
        if (frame_dt > 0.0) {
            png_w_ += (kz_ - 1.0) * vl * los_omega_.cross(u) * frame_dt;
            // fresh target velocity estimate (KF3D < target_state_max_range_m, else bbox regression)
            if (png_ct_gain_ > 0.0 && tgt_est_ok_ && tgt_est_t_ == detect_stamp_s_) {
                const Eigen::Vector3d vt = tgt_vel_est_ - tgt_vel_est_.dot(u) * u;
                const double k = std::min(1.0, png_ct_gain_ * frame_dt / std::max(png_ct_tau_s_, 1e-3));
                png_w_ += k * (vt - png_w_);
            }
            // Windup guard (runs 220633 / 220830): passed the target / flying sideways -> bleed w off
            if (vn > png_rate_min_speed_ && he_angle_deg_ > png_lead_reset_deg_)
                png_w_ *= std::exp(-frame_dt / std::max(png_lead_decay_s_, 1e-3));
        }
        if (png_w_.norm() > max_target_speed_) png_w_ *= max_target_speed_ / png_w_.norm();

        Eigen::Vector3d apn = Eigen::Vector3d::Zero();
        if (png_apn_gain_ > 0.0 && tgt_acc_ok_ && range_est_ > 0.0) {
            const Eigen::Vector3d ap = tgt_acc_est_ - tgt_acc_est_.dot(u) * u;
            const double vc = std::max(Vt.dot(u), png_rate_min_speed_);
            const double tgo = std::min(range_est_ / vc, png_apn_tgo_max_s_);
            apn = png_apn_gain_ * 0.5 * ap * tgo / vl;
        }
        const double lmax = std::sin(png_lead_max_deg_ * M_PI / 180.0);
        Eigen::Vector3d lead = png_w_ / vl + apn;
        if (lead.norm() > lmax) lead *= lmax / lead.norm();
        const Eigen::Vector3d dir = std::sqrt(std::max(0.0, 1.0 - lead.squaredNorm())) * u + lead;
        d_v_angle_z_ = std::atan2(dir(0), dir(1));
        d_v_angle_v_ = std::clamp(std::asin(std::clamp(dir(2), -1.0, 1.0)), -M_PI / 4.0, M_PI / 4.0);
        last_v_angle_v_ = d_v_angle_v_;
        last_v_angle_z_ = d_v_angle_z_;
        last_LOS_angle_v_ = los_f_v_;
        last_LOS_angle_z_ = los_f_z_;
        he_active_ = vn > png_rate_min_speed_ && he_angle_deg_ > png_lead_reset_deg_;   // w bleeding (log)
        lead_deg_ = std::asin(std::min(lead.norm(), 1.0)) * 180.0 / M_PI;
        apn_deg_  = std::asin(std::min(apn.norm(), 1.0)) * 180.0 / M_PI;
    }

    if (png_mode_ == 1) {
        const Eigen::Vector3d& u = u_los;
        const double gb = in_boost() ? png_gain_boost_ : 1.0;
        const double vc = std::max(Vt.dot(u), 1.0);   // closing speed ~ own speed along LOS (slow target)
        Eigen::Vector3d acc = gb * kz_ * vc * los_omega_.cross(u);

        // Slow (pursuit start): base = LOS. Adding the LOS to the actual velocity kept the takeoff climb
        // (vel_d -1.5 m/s at start) in the base: 30 deg up instead of the target's 8 deg, self-reinforcing
        const double vn = Vt.norm();
        Eigen::Vector3d base = Vt;
        if (vn < png_rate_min_speed_) base = png_rate_min_speed_ * u;

        // Heading-error guard. PN only nulls the LOS rate and its gain is N * V.u: with the velocity far off
        // the LOS the correction vanishes. Since png_mode 1 (runs 210453-214805) the pursuer climbed at the
        // 45 deg clamp (vel_d -18..-21 m/s 3 s into PURSUIT, was -2..-3 with mode 0), the target left the
        // bottom of the frame and the range grew. Angle beyond png_heading_err_max_deg is turned back
        // towards the LOS (pursuit) at png_heading_err_gain [1/s] per rad; below it PN keeps its lead angle
        if (png_heading_err_gain_ > 0.0 && base.norm() > 1e-3) {
            const Eigen::Vector3d vh = base.normalized();
            const double ang = std::acos(std::clamp(vh.dot(u), -1.0, 1.0));
            const double excess = ang - png_heading_err_max_deg_ * M_PI / 180.0;
            Eigen::Vector3d perp = u - u.dot(vh) * vh;
            if (excess > 0.0 && perp.norm() > 1e-6) {
                acc += png_heading_err_gain_ * std::max(vn, png_rate_min_speed_) * excess * perp.normalized();
                he_active_ = true;
            } else {
                he_active_ = false;
            }
            he_angle_deg_ = ang * 180.0 / M_PI;
        }
        if (acc.norm() > png_max_accel_) acc *= png_max_accel_ / acc.norm();
        png_a_cmd_ = acc;

        const Eigen::Vector3d dir = (base + acc * png_tau_v_s_).normalized();
        d_v_angle_z_ = std::atan2(dir(0), dir(1));
        d_v_angle_v_ = std::clamp(std::asin(std::clamp(dir(2), -1.0, 1.0)), -M_PI / 4.0, M_PI / 4.0);
        last_v_angle_v_ = d_v_angle_v_;
        last_v_angle_z_ = d_v_angle_z_;
        last_LOS_angle_v_ = los_f_v_;
        last_LOS_angle_z_ = los_f_z_;
    }

    // ---------- Step 6: 主动偏航跟踪（FOV Lock-On）----------
    // 将水平像素误差 ex 直接转换为偏航角速率指令，强制机头对准目标
    // d_yaw = k1 * ex + k2 * d(ex)/dt   [PD 控制，单位 rad/s]
    // ex > 0 表示目标在图像右侧 → 需要正偏航（顺时针 in NED）
    {
        double d_ex = ex_ - last_ex_;
        // 近距离目标角速度大：k1_yaw=0.0005 时 6 m 处 ex=-300 px 只给 -0.16 rad/s，3 m 处目标从画面左侧飞出
        // （run 20261031_134800）
        const double k1 = is_close() ? std::max(k1_yaw_, k1_yaw_close_) : k1_yaw_;
        // Error = NED LOS azimuth - heading (k1 [rad/s per px] * f = rad/s per rad, same small-angle gain
        // as on ex). ex mixes in roll: at 60-70 deg bank the target left the frame with ex ~ 0
        // (run 20261101_200807, 50 km/h orbit). Feedforward: the LOS azimuth rate, so a crossing target
        // is tracked without a steady-state pixel error (P alone needed ex ~ 600 px at 0.7 rad/s)
        const double az = std::atan2(Nt_ned(1), Nt_ned(0));
        const double t = detect_stamp_s_;
        if (last_az_t_ >= 0.0 && t > last_az_t_ && t - last_az_t_ < 0.3) {
            const double dt = t - last_az_t_;
            const double rate = std::remainder(az - last_az_, 2.0 * M_PI) / dt;
            const double a = dt / (yaw_ff_tau_s_ + dt);
            az_rate_ += a * (rate - az_rate_);
        } else {
            az_rate_ = 0.0;
        }
        last_az_ = az;
        last_az_t_ = t;
        const double az_err = std::remainder(az - yaw_, 2.0 * M_PI);
        d_yaw_ = k1 * focal_length_ * az_err + k2_yaw_ * d_ex + yaw_ff_gain_ * az_rate_;
        d_yaw_ = std::clamp(d_yaw_, -yaw_rate_max_, yaw_rate_max_);
        last_ex_ = ex_;
    }

    // ---------- Step 7: 发布 /vpng_data 调试话题 ----------
    DataMsg data{};
    data.d_v_angle_v   = (float)d_v_angle_v_;
    data.d_v_angle_z   = (float)d_v_angle_z_;
    data.v_angle_v     = (float)std::atan2(Vt(2), std::sqrt(Vt(1)*Vt(1)+Vt(0)*Vt(0)));
    data.v_angle_z     = (float)std::atan2(Vt(0), Vt(1));
    data.los_angle_v   = (float)LOS_angle_v_;
    data.los_angle_z   = (float)LOS_angle_z_;
    data.diff_los_angle_v = (float)(LOS_angle_v_ - last_LOS_angle_v_);
    data.diff_los_angle_z = (float)(LOS_angle_z_ - last_LOS_angle_z_);
    data.ex            = (float)ex_;
    data.ey            = (float)ey_;
    data.yaw           = (float)yaw_;
    data.pitch         = (float)pitch_;
    data.roll          = (float)roll_;
    data.pixel_u       = (float)(detect_x_ + detect_w_ / 2.0);
    data.pixel_v       = (float)(detect_y_ + detect_h_ / 2.0);
    data.vel_total     = (float)Vt.norm();
    data_pub_->publish(data);

    // ---------- Step 8: 更新统计计数 ----------
    stats_.total_detect_frames++;
    if (detect_w_ == -1) stats_.lost_frames_total++;
}

// ============================================================
//  状态机：TAKE_OFF
//  位置控制爬升到 standby_altitude_，等待悬停推力收敛
// ============================================================
void VisionPNG::handle_takeoff()
{
    const double now_s = this->now().seconds();

    // Give up instead of looping forever (arm rejected, offboard refused, no PX4 data, climb stalled, ...).
    // Never disarm here: the vehicle may be in the air (hand launch), and disarming there is a crash.
    // Armed -> PX4 lands it in place; not armed -> nothing to recover, just stop commanding
    if (takeoff_timeout_s_ > 0.0 && now_s - state_since_s_ >= takeoff_timeout_s_) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(1) << "TAKE_OFF not complete after " << now_s - state_since_s_
           << " s (takeoff_timeout_s=" << takeoff_timeout_s_ << "; px4_status=" << status_rx_
           << " local_pos=" << local_pos_rx_ << " odometry=" << odom_rx_ << " armed=" << armed_
           << " offboard=" << offboard_active_ << " preflight_ok=" << preflight_ok_ << " alt=" << agl()
           << "/" << ground_z_ - takeoff_target_z_ << " m AGL hover_thrust_ok=" << hover_thrust_ok_ << "): ";
        if (armed_) {
            // Land where it is: RTL would climb to RTL_RETURN_ALT and come back down onto the handler
            publish_vehicle_command(VehicleCommand::VEHICLE_CMD_NAV_LAND);
            os << "LAND commanded";
        } else {
            os << "vehicle not armed, nothing commanded";
        }
        abort_guidance(os.str());
        return;
    }

    // The reference is latched from PX4 data, so before that it must be there, valid and fresh: arming on a
    // stale / invalid local position would climb to an undefined x/y, and yaw_ is 0 until the first
    // vehicle_odometry. After the latch the setpoints keep streaming even if a message drops (the heartbeat
    // keeps offboard alive; PX4 and takeoff_timeout_s deal with a real loss)
    if (!takeoff_xy_init_) {
        constexpr double kFreshS = 1.0;
        const bool st_ok  = status_rx_    && now_s - last_status_s_    < kFreshS;
        const bool pos_ok = local_pos_rx_ && now_s - last_local_pos_s_ < kFreshS;
        const bool od_ok  = odom_rx_      && now_s - last_odom_s_      < kFreshS;
        if (!st_ok || !pos_ok || !od_ok) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "[TAKEOFF] waiting for PX4 %s",
                                 !st_ok ? "vehicle_status_v1 (fresh)"
                                 : !pos_ok ? "valid, fresh vehicle_local_position" : "fresh vehicle_odometry");
            return;
        }
    }
    // PX4 would refuse the arm command anyway; say so instead of retrying it silently every 0.5 s.
    // (An already armed vehicle, e.g. started in the air by the drone handler, skips this)
    if (!armed_ && !preflight_ok_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[TAKEOFF] PX4 preflight checks fail: cannot arm (check QGC / pre_flight_checks)");
        return;
    }
    // Latch the take-off reference once: climb in place, hold the heading, and measure the ground level.
    // The local origin is where the EKF started, not necessarily where the vehicle stands (x/y) nor at
    // ground level (z: baro origin / EKF reset)
    if (!takeoff_xy_init_) {
        takeoff_x_ = local_x_;
        takeoff_y_ = local_y_;
        takeoff_yaw_ = (float)yaw_;
        if (std::abs(pitch_) > 1.05 || std::abs(roll_) > 1.05)   // ~60 deg: heading from the quaternion is unreliable
            log_event("TAKE_OFF: vehicle is strongly tilted (roll/pitch > 60 deg): the latched heading may be "
                      "wrong; hold the vehicle closer to level while it is armed", true);
        if (start_agl_m_ > 0.0) {
            ground_z_ = (float)start_agl_m_;   // hand launch / airborne start: declared height of the EKF origin
        } else if (!armed_) {
            ground_z_ = local_z_;              // ground start: we stand on the ground right now
        } else {
            // Already armed with start_agl_m == 0: probably started in the air by the drone handler
            ground_z_ = 0.0f;
            log_event("TAKE_OFF: vehicle already armed but start_agl_m=0: assuming local z=0 is the ground; "
                      "set start_agl_m to the power-on height for an airborne start", true);
        }
        // Hand launch: the vehicle is released at 1.5-2 m (height varies and start_agl_m is only approximate).
        // Never command a point below the release point: it would descend into the handler / pole.
        // Ground start: release point == ground, so this is just standby_z()
        takeoff_target_z_ = std::min(standby_z(), local_z_);
        takeoff_sp_z_ = local_z_;
        takeoff_sp_t_ = now_s;
        takeoff_xy_init_ = true;
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << "TAKE_OFF reference latched: x=" << takeoff_x_
           << " y=" << takeoff_y_ << " yaw=" << takeoff_yaw_ * 180.0 / M_PI << " deg ground_z=" << ground_z_
           << " local_z=" << local_z_ << " (" << agl() << " m AGL) -> target z=" << takeoff_target_z_
           << " (standby z=" << standby_z() << ")";
        log_event(os.str());
    }
    // Ramp the z setpoint (only once armed; before that it follows the measured z, so arming does not
    // start with a step to the target). Hand launch: target == release point, nothing to ramp
    const double ramp_dt = std::clamp(now_s - takeoff_sp_t_, 0.0, 0.1);
    takeoff_sp_t_ = now_s;
    if (takeoff_climb_speed_ <= 0.0) {
        takeoff_sp_z_ = takeoff_target_z_;
    } else if (!armed_) {
        takeoff_sp_z_ = local_z_;
    } else {
        const float step = (float)(takeoff_climb_speed_ * ramp_dt);
        takeoff_sp_z_ += std::clamp(takeoff_target_z_ - takeoff_sp_z_, -step, step);
    }
    // The offboard heartbeat + setpoint stream starts at once; arm / offboard are only requested after ~1 s of
    // it: PX4 refuses the offboard switch without a stream, so the first requests would just be rejected
    const int arm_after_frames = std::min(takeoff_frames_, 200);
    if (takeoff_counter_ >= arm_after_frames) ensure_armed_offboard();
    publish_offboard_position_mode();
    publish_position_setpoint(takeoff_x_, takeoff_y_, takeoff_sp_z_, takeoff_yaw_);

    if (takeoff_counter_ < takeoff_frames_) {
        takeoff_counter_++;
        return;
    }

    // 高度到位且悬停推力已收敛
    float alt_err = std::abs(local_z_ - takeoff_target_z_);
    // Done = armed and within 0.5 m of standby, continuously for a hold time. A single pass through the band
    // (fast climb, overshoot) must not end TAKE_OFF. With a converged hover-thrust estimate a short hold is
    // enough; without it (firmware without that DDS topic, or an airborne start: PX4 takes the power-on
    // point as ground, dist_bottom ~ 0 < 1 m, and the estimator never publishes - seen stuck 60+ s) the
    // full takeoff_hold_s is required
    if (armed_ && alt_err < 0.5f) {
        if (takeoff_alt_ok_since_ < 0.0) takeoff_alt_ok_since_ = now_s;
    } else {
        takeoff_alt_ok_since_ = -1.0;
    }
    const double need_hold_s = hover_thrust_ok_ ? std::min(takeoff_hold_s_, 0.5) : takeoff_hold_s_;
    const bool hold_ok = takeoff_alt_ok_since_ >= 0.0 && now_s - takeoff_alt_ok_since_ >= need_hold_s;
    if (hold_ok) {
        mission_.t_takeoff_done = (this->now() - start_time_).seconds();
        scan_center_yaw_ = yaw_;
        scan_dir_ = 1.0f;
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << "takeoff complete: alt=" << agl()
           << " m AGL hover_thrust=" << hover_thrust_ << " after " << mission_.t_takeoff_done
           << " s, hovering and searching for target";
        if (search_sector_deg_ > 0.0)
            os << " (yaw sweep " << search_sector_deg_ << " deg around heading "
               << scan_center_yaw_ * 180.0 / M_PI << " deg)";
        set_state(VpngState::SEARCHING, os.str());
    } else {
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
            "[TAKEOFF] alt=%.2f/%.2f m AGL armed=%s offboard=%s hover_ok=%s hold=%.1f/%.1f s",
            agl(), ground_z_ - takeoff_target_z_, armed_ ? "YES" : "NO", offboard_active_ ? "YES" : "NO",
            hover_thrust_ok_ ? "YES" : "NO",
            takeoff_alt_ok_since_ >= 0.0 ? now_s - takeoff_alt_ok_since_ : 0.0, need_hold_s);
    }
}

// ============================================================
//  状态机：SEARCHING
//  已到达待机高度，等待视觉检测到目标
// ============================================================
void VisionPNG::handle_searching()
{
    if (no_target_timeout()) return;
    // 悬停在待机高度，在 search_sector_deg_ 扇区内来回偏航扫描，等待目标出现。
    // 检测器 CANDIDATE（确认中）或已 LOCKED 等待 relock_confirm_frames 时停止转动：
    // 转动中目标在画面中的位移会让确认失败（见 handle_track_lost）
    float yaw_rate = 0.0f;
    const bool holding = detect_status_ == RectMsg::STATUS_CANDIDATE ||
                         detect_status_ == RectMsg::STATUS_LOCKED;
    if (search_sector_deg_ > 0.0) {
        const double half = 0.5 * search_sector_deg_ * M_PI / 180.0;
        const double err = std::remainder(yaw_ - scan_center_yaw_, 2.0 * M_PI);
        if (err >= half) scan_dir_ = -1.0f;
        else if (err <= -half) scan_dir_ = 1.0f;
        if (!holding) yaw_rate = scan_dir_ * (float)search_scan_rate_;
    }
    const float climb = (float)search_climb_speed_;
    const float vz = std::max(-climb, std::min(climb, standby_z() - local_z_));
    publish_offboard_velocity_mode();
    publish_velocity_setpoint(0.0f, 0.0f, vz, yaw_rate);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
        "[SEARCHING] 等待视觉检测目标... alt=%.2f m AGL yaw=%.0f deg (sector centre %.0f) yaw_rate=%.2f detect_w=%d",
        agl(), yaw_ * 180.0 / M_PI, scan_center_yaw_ * 180.0 / M_PI, yaw_rate, detect_w_);

    // 目标检测到：由 detect_sub_ 回调切换到 PURSUIT
}

// ============================================================
//  状态机：PURSUIT
//  基于视觉 PNG 导引冲向目标
// ============================================================
void VisionPNG::handle_pursuit()
{
    ensure_armed_offboard();

    // ---- 统计：真实距离（GPS，仅日志；不改变导引状态）----
    save_stats_to_csv();

    // ---- 目标丢失分级处理 ----
    if (lost_frames_ > 0) {
        const double now_s = this->now().seconds();
        const double lost_s = (this->now() - lost_since_).seconds();

        // 末段盲飞：丢失前估计距离已很近（实测 5-11 m 时跟踪器常丢锁，而目标仍在画面中央），
        // 按估计的目标运动飞向拦截点，而不是减速、爬升、扫描
        // 单帧闪断（lost_frames_==1）交给下面的惯性续飞
        if (!terminal_active_ && lost_frames_ >= 2 && tgt_est_ok_ &&
            range_est_ > 0.0 && range_est_ < terminal_range_m_) {
            const Eigen::Vector3d p_own(local_x_, local_y_, local_z_);
            const Eigen::Vector3d rel = tgt_pos_est_ + tgt_vel_est_ * (now_s - tgt_est_t_) - p_own;
            // 丢锁时常还在加速（实测 4-6 m/s），按 speed_cmd 算的 t_go 偏短 → 用当前速度与 speed_cmd 的均值
            const double v_own = std::sqrt(vx_*vx_ + vy_*vy_ + vz_*vz_);
            const double t_go = rel.norm() / std::max(0.5 * (v_own + current_speed_cmd()), 2.0);
            const double hold = std::min(terminal_max_s_, t_go + terminal_margin_s_);
            terminal_active_ = true;
            terminal_until_ = now_s + hold;
            std::ostringstream os;
            os << std::fixed << std::setprecision(2)
               << "TERMINAL: target lost at est. range " << range_est_ << " m (bbox_w="
               << last_lock_w_ << "px), flying blind to predicted intercept for up to " << hold
               << " s, target vel est=(" << tgt_vel_est_(0) << "," << tgt_vel_est_(1) << ","
               << tgt_vel_est_(2) << ") m/s";
            if (target_pos_ok_) os << " | GPS dist=" << mission_.dist << " m (log only)";
            log_event(os.str());
        }
        if (terminal_active_) {
            float vx, vy, vz, yr;
            if (now_s < terminal_until_ && terminal_intercept_cmd(vx, vy, vz, yr)) {
                coast_vx_ = vx; coast_vy_ = vy; coast_vz_ = vz;
                publish_offboard_velocity_mode();
                publish_velocity_setpoint(vx, vy, vz, yr);
                return;
            }
            terminal_active_ = false;
            coasting_ = false;
            std::ostringstream os;
            os << std::fixed << std::setprecision(2) << "TERMINAL ended without re-acquiring target ("
               << lost_s << " s blind), climbing to standby altitude and sweeping yaw";
            if (target_pos_ok_) os << " | GPS dist=" << mission_.dist << " m (log only)";
            set_state(VpngState::TRACK_LOST, os.str());
            return;
        }

        const bool keep_coasting = lost_frames_ < coast_thresh_;
        if (keep_coasting) {
            if (!coasting_) {
                coasting_ = true;
                std::ostringstream os;
                os << std::fixed << std::setprecision(2)
                   << "target not visible (last bbox_w=" << last_lock_w_
                   << "px, est. range " << range_est_ << " m), holding last velocity ("
                   << std::sqrt(coast_vx_*coast_vx_ + coast_vy_*coast_vy_ + coast_vz_*coast_vz_)
                   << " m/s) for up to " << coast_thresh_ << " frames";
                log_event(os.str());
            }
            // 惯性续飞，保持上一帧速度+偏航，同时继续旋转机头寻找目标
            publish_offboard_velocity_mode();
            publish_velocity_setpoint(coast_vx_, coast_vy_, coast_vz_, (float)d_yaw_);
            return;
        }

        if (lost_frames_ < lost_thresh_) {
            // 惯性续飞结束仍未重新锁定：刹车（速度指令 0，按 max_accel 减速），机头继续转向目标离开的一侧。
            // 原来这里落到下面的 PNG，用陈旧的 d_v_angle 以 speed_cmd（70 m/s）再全速飞 1 s，
            // 脱靶或锁到误检后无人机飞出几百米（run 20261031_182649：flown 458 m，目标 243 m 外）
            if (!braking_) {
                braking_ = true;
                std::ostringstream os;
                os << std::fixed << std::setprecision(2) << "target still not visible after " << lost_frames_
                   << " frames, braking to hover (speed " << std::sqrt(vx_*vx_ + vy_*vy_ + vz_*vz_)
                   << " m/s) until re-lock or " << lost_thresh_ << " frames";
                log_event(os.str());
            }
            publish_offboard_velocity_mode();
            publish_velocity_setpoint(0.0f, 0.0f, 0.0f, (float)d_yaw_);
            return;
        }
        coasting_ = false;
        braking_ = false;
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << "target lost for " << lost_s << " s ("
           << lost_frames_ << " frames), stopping, climbing to standby altitude ("
           << -standby_altitude_ << " m AGL, now " << agl() << " m) and sweeping yaw "
           << (ex_ < 0.0 ? "left" : "right") << " at " << search_yaw_rate_ << " rad/s";
        set_state(VpngState::TRACK_LOST, os.str());
        return;
    }
    if (terminal_active_) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(2) << "TERMINAL: target re-acquired (bbox_w="
           << detect_w_ << "px, est. range " << range_est_ << " m), back to PNG";
        log_event(os.str());
        // 盲飞期间航向已按拦截点改变，PNG 的基准角（last_v_angle）已过时：从当前 LOS 重新初始化
        png_initialized_ = false;
    }
    terminal_active_ = false;
    coasting_ = false;
    if (braking_) {
        // 刹车期间航向/速度已变，PNG 基准角过时：从当前 LOS 重新初始化
        png_initialized_ = false;
        braking_ = false;
    }

    // ---- 正常追踪：锁定后直接用 speed_cmd ----
    // 原来 |V|+d_gain 渐进加速：近距离机动时速度掉到 2.6-5 m/s，追 2.5 m/s 的目标接近速度只有 ~2.5 m/s
    // （加速度由 PX4 MPC_ACC_HOR 限制，这里不需要再斜坡）
    Eigen::Vector3d Vt(vx_, vy_, vz_);
    double d_v = current_speed_cmd();

    // ---- Terminal speed hold ----
    // Run 20261101_202159: still accelerating 39 -> 44 m/s over the last 13 m, pitch -36 deg, cmd_vd
    // -10.5 vs actual -5.6 m/s; the miss built up while along-track acceleration and steering competed
    if (hold_speed_range_m_ > 0.0 && range_est_ > 0.0 && range_est_ < hold_speed_range_m_) {
        if (hold_speed_ms_ < 0.0) {
            // Floor: after a pass the pursuer re-locks inside the hold range at 1-5 m/s; latching that
            // made every repeat pass crawl at 4-12 m/s nose-up (runs 20261101_203723/_203922)
            hold_speed_ms_ = std::max(Vt.norm(), hold_speed_min_ms_);
            std::ostringstream os;
            os << std::fixed << std::setprecision(2) << "speed hold: est. range " << range_est_
               << " m, holding " << hold_speed_ms_ << " m/s | GPS dist=" << mission_.dist << " m (log only)";
            log_event(os.str());
        }
        d_v = std::min(d_v, hold_speed_ms_);
    } else if (range_est_ < 0.0 || range_est_ > 1.5 * hold_speed_range_m_) {
        hold_speed_ms_ = -1.0;   // range unknown / target far again: release
    }

    // ---- 视场保护：目标接近画面上沿时停止加速 / 减速 ----
    // 加速前倾使上仰 35° 的相机朝下：83 m/s 指令下 34 m/s 时俯仰 -62°，目标从画面上沿飞出，
    // 20 m 处丢锁（run 20261101_081456，bbox_y 426 -> 2）。不再加速则前倾减小，减速则抬头，目标回到画面内
    if (fov_guard_top_frac_ > 0.0) {
        const double y_frac = (ey_ + image_height_ / 2.0) / image_height_;   // 0 = 上沿
        const double v_now = Vt.norm();
        if (y_frac < fov_guard_top_frac_ / 2.0) {
            d_v = std::min(d_v, std::max(0.0, v_now - fov_guard_decel_ms_));
        } else if (y_frac < fov_guard_top_frac_) {
            d_v = std::min(d_v, v_now);
        }
    }

    // 从 PNG 角度合成 NED 速度指令
    float vx_cmd = (float)(std::cos(d_v_angle_v_) * std::sin(d_v_angle_z_) * d_v);  // N
    float vy_cmd = (float)(std::cos(d_v_angle_v_) * std::cos(d_v_angle_z_) * d_v);  // E
    float vz_cmd = (float)(std::sin(d_v_angle_v_) * d_v);                            // D

    // ---- 垂直 LOS 补偿 ----
    // 原实现 vz += k_ey * ey 用的是原始像素误差，其中混有自身俯仰：减速抬头 7 deg 时目标在画面中
    // 下移 ~170 px，指令下降 3.8 m/s，无人机从目标下方穿过（run 20261031_133811：高度 7.3 -> 3.3 m，
    // 目标 5.2 m）。现在用姿态补偿后的 NED LOS 仰角与 PNG 期望速度仰角之差，换算成等效像素：
    // ey_level = f * tan(LOS_v - dV_v)，增益/限幅含义不变
    // png_mode 2 is anchored on the LOS already: this pursuit term would only pull the vertical lead out
    if (png_mode_ != 2) {
        const double el_err = std::clamp(LOS_angle_v_ - d_v_angle_v_, -0.6, 0.6);
        ey_level_ = focal_length_ * std::tan(el_err);
        float vz_ey = (float)(k_ey_ * ey_level_);
        vz_ey = std::max(-3.0f, std::min(3.0f, vz_ey));
        vz_cmd += vz_ey;
    }

    // ---- Velocity lag feedback (PNG branch, mid/close range) ----
    // PX4 trails the commanded direction by 4-5 m/s cross-track at 40 m/s; PNG integrates LOS changes
    // only, so this lag becomes miss. Subtract png_lag_gain x the actual velocity component
    // perpendicular to the PNG direction, keep the magnitude
    // png_mode 1 already builds the direction from the actual velocity: this would count the lag twice
    // png_mode 2: the LOS-anchored direction is the target, so the lag is fed back at every range
    const double lag_gain = png_mode_ == 2 ? png2_lag_gain_ : png_lag_gain_;
    if (((png_mode_ == 0 && in_boost()) || png_mode_ == 2) && lag_gain > 0.0 && pursuit_mix_ <= 0.0) {
        Eigen::Vector3d v_png(vx_cmd, vy_cmd, vz_cmd);
        const double n = v_png.norm();
        if (n > 1.0) {
            const Eigen::Vector3d u = v_png / n;
            v_png -= lag_gain * (Vt - Vt.dot(u) * u);
            v_png = v_png.normalized() * n;
            vx_cmd = (float)v_png(0); vy_cmd = (float)v_png(1); vz_cmd = (float)v_png(2);
        }
    }

    // ---- 纯追踪混合（pursuit_mix）----
    // PNG 角度积分只响应 LOS 角变化，不消除已累积的横向偏差：静止目标 run 20261031_163741 中
    // 最后 15 m 横向偏 1.3-1.9 m、垂直偏 1.7 m 始终未修正。速度方向按 pursuit_mix 向实测 LOS 方向混合；
    // 静止目标用 1.0（纯追踪，偏差直接归零），机动目标保持 0（PNG 提前量）
    if (pursuit_mix_ > 0.0 && LOS_vec_.norm() > 0.5) {
        Eigen::Vector3d u = LOS_vec_.normalized();

        // 从下方接近：YOLO 在草地背景下几乎检测不到目标（README 2026-10-30），追踪机升到目标高度后
        // 目标落到地平线/草地背景上，最后 ~20 m 全程丢失（hover45 + pursuit_mix=1 实测 0.72 m 脱靶）。速度方向比 LOS 低
        // approach_below_deg，目标仰角随接近而增大，始终在天空背景中；估计距离从 below_blend_range_m
        // 到 below_final_range_m 偏置线性减到 0，最后一段纯追踪直接撞击。距离未知（远处小框）= 全偏置
        const double uh = std::hypot(u(0), u(1));
        if (approach_below_deg_ > 0.0 && uh > 1e-3) {
            double f = 1.0;
            if (range_est_ > 0.0) {
                const double span = std::max(below_blend_range_m_ - below_final_range_m_, 0.1);
                f = std::clamp((range_est_ - below_final_range_m_) / span, 0.0, 1.0);
            }
            const double el = std::atan2(-u(2), uh) - f * approach_below_deg_ * M_PI / 180.0;
            u = Eigen::Vector3d(std::cos(el) * u(0) / uh, std::cos(el) * u(1) / uh, -std::sin(el));
        }

        // 速度跟踪滞后补偿：PX4 速度环跟不上方向变化时，实测速度垂直于期望方向的分量就是脱靶的来源
        // （hover45 + pursuit_mix=1 实测：0.49 / 0.72 m 擦过）。从指令中减去 los_perp_gain × 该分量，横向误差更快归零
        Eigen::Vector3d v_pp = u * d_v;
        const Eigen::Vector3d v_act(vx_, vy_, vz_);
        v_pp -= los_perp_gain_ * (v_act - v_act.dot(u) * u);
        // 补偿后保持速度大小 d_v，避免补偿项改变接近速度
        if (v_pp.norm() > 1e-3) v_pp = v_pp.normalized() * d_v;

        const Eigen::Vector3d v_png(vx_cmd, vy_cmd, vz_cmd);
        const Eigen::Vector3d v = (1.0 - pursuit_mix_) * v_png + pursuit_mix_ * v_pp;
        vx_cmd = (float)v(0); vy_cmd = (float)v(1); vz_cmd = (float)v(2);
    }

    // 缓存速度供惯性续飞使用
    coast_vx_  = vx_cmd;
    coast_vy_  = vy_cmd;
    coast_vz_  = vz_cmd;
    coast_yaw_ = (float)d_yaw_;

    publish_offboard_velocity_mode();
    publish_velocity_setpoint(vx_cmd, vy_cmd, vz_cmd, (float)d_yaw_);

    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 200,
        "[PURSUIT] v_cmd=(%.2f,%.2f,%.2f) yaw_r=%.3f |V|=%.2f ex=%.0f ey=%.0f",
        vx_cmd, vy_cmd, vz_cmd, d_yaw_, Vt.norm(), ex_, ey_);
}

// ============================================================
//  状态机：TRACK_LOST
//  目标长时间丢失（> lost_thresh_ 帧），制动减速并原地慢旋寻找目标
// ============================================================
void VisionPNG::handle_track_lost()
{
    if (no_target_timeout()) return;
    // 原实现：零速度 + 沿用丢失前的 d_yaw_ 慢旋（实测 0.235 rad/s）。追踪中无人机常已降到 ~1 m，
    // 目标在 5 m 高、6-9 m 外，仰角 ~30° 超出相机半垂直视场 ~21°，原地旋转 60+ s 也看不到目标。
    // 现在：水平制动，回到待机高度，同时向目标离开画面的一侧（最后 ex 的符号）匀速扫描
    // 检测器处于 CANDIDATE（正在连续确认）时停止扫描：0.5 rad/s 下目标每 0.1 s 在画面中移动
    // 120-180 px，远超确认允许的位移（2.5 倍 bbox ≈ 70 px），实测搜索中 11 次检出全部确认失败
    const float yaw_dir = (ex_ < 0.0) ? -1.0f : 1.0f;
    const bool confirming = detect_status_ == RectMsg::STATUS_CANDIDATE;
    const float search_yaw = confirming ? 0.0f : yaw_dir * (float)search_yaw_rate_;
    // Descent faster than the climb: after an overshoot the pursuer ended 42 m up, 150 m from a target at
    // 10 m; the 35 deg up-tilted camera (bottom edge ~7 deg below the horizon) could not see it and the
    // 1.5 m/s descent took 30 s (run 20261101_201351). NED: vz > 0 = down
    const float climb = (float)search_climb_speed_;
    const float vz = std::clamp(standby_z() - local_z_, -climb, (float)search_descend_speed_);
    publish_offboard_velocity_mode();
    publish_velocity_setpoint(0.0f, 0.0f, vz, search_yaw);

    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
        "[TRACK_LOST] 回到待机高度并扫描搜索目标... alt=%.2f/%.2f m yaw_rate=%.2f",
        agl(), -standby_altitude_, search_yaw);

    // 恢复逻辑由 detect_sub_ 回调处理
}

// ============================================================
//  像素误差 → NED LOS 单位向量
//  与 los_control.cpp 一致：Nt = [ex, ey, focal]，相机系 → 机体系（R_c2b）→ NED（ZYX 欧拉角）
// ============================================================
Eigen::Vector3d VisionPNG::los_ned(double ex, double ey) const
{
    return los_ned(ex, ey, roll_, pitch_, yaw_);
}

Eigen::Vector3d VisionPNG::los_ned(double ex, double ey, double roll, double pitch, double yaw) const
{
    const Eigen::Vector3d Nt(ex, ey, focal_length_);
    const Eigen::Matrix3d R_b2n = (Eigen::AngleAxisd(yaw,   Eigen::Vector3d::UnitZ())
                                 * Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY())
                                 * Eigen::AngleAxisd(roll,  Eigen::Vector3d::UnitX())).toRotationMatrix();
    return (R_b2n * R_c2b_ * Nt).normalized();
}

bool VisionPNG::pose_at(double t, PoseSample& out) const
{
    if (pose_hist_.empty()) return false;
    if (t <= pose_hist_.front().t) { out = pose_hist_.front(); return true; }
    if (t >= pose_hist_.back().t)  { out = pose_hist_.back();  return true; }
    for (size_t i = 1; i < pose_hist_.size(); ++i) {
        const auto& b = pose_hist_[i];
        if (b.t < t) continue;
        const auto& a = pose_hist_[i - 1];
        const double f = (t - a.t) / std::max(b.t - a.t, 1e-6);
        auto lerp_ang = [f](double x, double y) {
            double d = y - x;
            while (d >  M_PI) d -= 2.0 * M_PI;
            while (d < -M_PI) d += 2.0 * M_PI;
            return x + f * d;
        };
        out = {t, lerp_ang(a.roll, b.roll), lerp_ang(a.pitch, b.pitch), lerp_ang(a.yaw, b.yaw),
               a.p + f * (b.p - a.p)};
        return true;
    }
    out = pose_hist_.back();
    return true;
}

// ============================================================
//  目标运动估计（每个有效 LOCKED bbox 调用一次）
//  R = focal * W / bbox_w；目标位置 = 自身本地位置 + R * LOS；
//  目标速度 = 窗口内位置的最小二乘斜率。只用视觉 + 自身位置，不读目标 GPS。
// ============================================================
void VisionPNG::update_target_estimate()
{
    // Acceleration is kept through short losses (TERMINAL) and dropped once stale
    if (tgt_acc_ok_ && detect_stamp_s_ - tgt_acc_t_ > 0.5) { tgt_acc_ok_ = false; tgt_acc_est_.setZero(); }
    update_target_estimate_regression();
    tgt_src_ = 0;
    // range_est_ (and every range threshold) stays on the bbox model; only position/velocity are replaced.
    // No estimate from the regression (bbox < range_min_bbox_px, no pose): keep it off, as before
    // tgt_est_t_ != this frame: the regression returned early (no pose), nothing new to replace
    if (!tgt_est_ok_ || target_state_source_ != 1 || tgt_est_t_ != detect_stamp_s_) return;
    PoseSample ps;
    if (!pose_at(tgt_est_t_, ps)) return;
    if (apply_detector_state(tgt_est_t_, ps.p)) tgt_src_ = 1;
}

// Detector TargetKF3D state at its capture stamp, extrapolated to ts. Used only when converged
// (>= target_state_min_updates) and fresh (fused within target_state_max_age_s, stamp within that of ts)
bool VisionPNG::apply_detector_state(double ts, const Eigen::Vector3d& p_own)
{
    if (!target_state_rx_) return false;
    // Far away the KF3D velocity is noisier than the regression (A/B 213800 vs 214355: perp error
    // 1.90 / 2.04 m/s at 30-60 / >60 m vs 1.63 / 0.92; better below 30 m). Same bbox range as the thresholds
    if (target_state_max_range_m_ > 0.0 && !(range_est_ > 0.0 && range_est_ < target_state_max_range_m_))
        return false;
    const auto& m = target_state_;
    if (!m.valid || (int)m.updates < target_state_min_updates_ || m.time_since_update_s < 0.0f ||
        m.time_since_update_s > target_state_max_age_s_)
        return false;
    const double t_msg = rclcpp::Time(m.header.stamp, RCL_ROS_TIME).seconds();
    const double dt = ts - t_msg;
    if (std::abs(dt) > target_state_max_age_s_) return false;
    Eigen::Vector3d v(m.velocity_ned[0], m.velocity_ned[1], m.velocity_ned[2]);
    const Eigen::Vector3d p = Eigen::Vector3d(m.position_ned[0], m.position_ned[1], m.position_ned[2]) + v * dt;
    if (target_state_vel_perp_only_) {
        const Eigen::Vector3d rel = p - p_own;
        if (rel.norm() < 1e-3) return false;
        const Eigen::Vector3d u = rel.normalized();
        v -= v.dot(u) * u;
    }
    if (v.norm() > max_target_speed_) return false;   // diverged: keep the regression
    if (pursuit_mix_ >= 1.0) v.setZero();             // stationary-target mode (see regression)
    // Singer acceleration (APN, TERMINAL): only from a converged, fresh KF3D state, clamped
    if (m.has_acceleration && pursuit_mix_ < 1.0) {
        Eigen::Vector3d a(m.acceleration_ned[0], m.acceleration_ned[1], m.acceleration_ned[2]);
        if (a.norm() > png_apn_max_acc_) a *= png_apn_max_acc_ / a.norm();
        tgt_acc_est_ = a;
        tgt_acc_ok_ = true;
        tgt_acc_t_ = ts;
    }
    tgt_pos_est_ = p;
    tgt_vel_est_ = v;
    tgt_est_t_   = ts;
    return true;
}

void VisionPNG::update_target_estimate_regression()
{
    if (detect_w_ <= 0) return;
    // 远处小框：检测器框宽有下限（run 20261031_162132：真值 45 m 时 bbox_w=7 px，按宽度估计 17.7 m），
    // 估计距离 < terminal_range_m 会让 45 m 外的单帧闪断触发末段盲飞，飞向错误的拦截点。
    // 小于 range_min_bbox_px 时距离未知：不做末段盲飞 / 近距离处理，只用 PNG + 惯性续飞
    if (detect_w_ < range_min_bbox_px_) {
        range_est_ = -1.0;
        tgt_est_ok_ = false;
        tgt_samples_.clear();
        tgt_vel_est_.setZero();
        tgt_vel_good_t_ = -1.0;
        return;
    }
    // 一切按图像时刻计算：该时刻的自身姿态 + 位置
    const double ts = detect_stamp_s_;
    PoseSample ps;
    if (!pose_at(ts, ps)) return;
    const double r_meas = std::max(0.5, focal_length_ * target_width_m_ / detect_w_);
    // bbox 宽度逐帧抖动 ±1-2 px（远处 ±10%），轻度低通
    range_est_ = (range_est_ < 0.0) ? r_meas : 0.6 * range_est_ + 0.4 * r_meas;

    const double cx = detect_x_ + detect_w_ / 2.0 - image_width_ / 2.0;
    const double cy = detect_y_ + detect_h_ / 2.0 - image_height_ / 2.0;
    const Eigen::Vector3d p_tgt = ps.p + range_est_ * los_ned(cx, cy, ps.roll, ps.pitch, ps.yaw);

    // 长时间未见（> 窗口）后重新锁定：旧样本作废
    if (!tgt_samples_.empty() && ts - tgt_samples_.back().t > target_vel_window_s_) tgt_samples_.clear();
    tgt_samples_.push_back({ts, p_tgt});
    while (!tgt_samples_.empty() && ts - tgt_samples_.front().t > target_vel_window_s_)
        tgt_samples_.pop_front();

    tgt_pos_est_ = p_tgt;
    tgt_est_t_   = ts;
    tgt_est_ok_  = true;

    // 最小二乘斜率；样本太少/时间跨度太短 → 速度未知，按静止目标处理
    const size_t n = tgt_samples_.size();
    // Too few samples: keep the last accepted velocity for up to 1 s instead of zeroing it. Zeroing made the
    // TERMINAL blind flight aim at a stationary target right after a re-lock (runs 20261101_220633:
    // target vel est (0,0,0) in 3 of 4 TERMINAL entries, true target speed 14 m/s)
    if (n < 4 || ts - tgt_samples_.front().t < 0.2) {
        if (tgt_vel_good_t_ < 0.0 || ts - tgt_vel_good_t_ > 1.0) tgt_vel_est_.setZero();
        return;
    }
    double t_mean = 0.0;
    Eigen::Vector3d p_mean = Eigen::Vector3d::Zero();
    for (const auto& s : tgt_samples_) { t_mean += s.t; p_mean += s.p; }
    t_mean /= n; p_mean /= (double)n;
    double stt = 0.0;
    Eigen::Vector3d stp = Eigen::Vector3d::Zero();
    for (const auto& s : tgt_samples_) {
        const double dt = s.t - t_mean;
        stt += dt * dt;
        stp += dt * (s.p - p_mean);
    }
    Eigen::Vector3d v = stp / std::max(stt, 1e-6);
    // 位置取回归直线在本帧时刻的值，而不是单帧测量：单帧 bbox 中心/宽度抖动和姿态误差
    // 直接变成拦截点误差（run 20261031_125250：最后一帧 LOS 偏 ~3 deg，12.8 m 处 0.66 m，盲飞无法修正）
    tgt_pos_est_ = p_mean + v * (ts - t_mean);
    // 只保留垂直于 LOS 的分量：方位变化测得准，沿 LOS 的分量来自 bbox 宽度变化（滤波滞后 + 抖动，
    // 实测估计 4-10 m/s，真值 2.5 m/s）。拦截方向只取决于垂直分量，沿 LOS 分量只影响到达时间
    const Eigen::Vector3d u = (p_tgt - ps.p).normalized();
    v -= v.dot(u) * u;
    if (v.norm() > max_target_speed_) {
        // Outlier: keep the previous estimate (recent) rather than switching to a stationary target
        if (tgt_vel_good_t_ < 0.0 || ts - tgt_vel_good_t_ > 1.0) tgt_vel_est_.setZero();
        return;
    }
    tgt_vel_good_t_ = ts;
    // pursuit_mix = 1 是静止目标模式：估计速度只是噪声（静止目标实测 2-5 m/s），
    // 末段盲飞按它外推会把拦截点横向偏出 1-2 m（run 20261101_080841）
    if (pursuit_mix_ >= 1.0) v.setZero();
    tgt_vel_est_ = v;
}

bool VisionPNG::is_close() const
{
    return close_range_m_ > 0.0 && range_est_ > 0.0 && range_est_ < close_range_m_;
}

bool VisionPNG::in_boost() const
{
    return png_boost_range_m_ > 0.0 && range_est_ > 0.0 && range_est_ < png_boost_range_m_;
}

double VisionPNG::current_speed_cmd() const
{
    if (approach_speed_ > 0.0 && range_est_ > 0.0 && range_est_ < approach_range_m_)
        return std::min(speed_cmd_, approach_speed_);
    return speed_cmd_;
}

// ============================================================
//  末段盲飞：飞向估计目标的拦截点（碰撞航线）
//  目标位置按估计速度外推到当前时刻；t_go 迭代求解 |r + v_t*t_go| = speed*t_go
//  每个控制周期用自身最新位置重算（自身被风吹偏也能修正）
// ============================================================
bool VisionPNG::terminal_intercept_cmd(float& vx, float& vy, float& vz, float& yaw_rate)
{
    if (!tgt_est_ok_) return false;
    const double now_s = this->now().seconds();
    const Eigen::Vector3d p_own(local_x_, local_y_, local_z_);
    // Constant-acceleration extrapolation when the Singer acceleration is known (zero otherwise)
    const Eigen::Vector3d acc = tgt_acc_ok_ ? tgt_acc_est_ : Eigen::Vector3d::Zero();
    const double te = now_s - tgt_est_t_;
    const Eigen::Vector3d r = tgt_pos_est_ + tgt_vel_est_ * te + 0.5 * acc * te * te - p_own;
    const Eigen::Vector3d vt_now = tgt_vel_est_ + acc * te;
    const double V = std::max(current_speed_cmd(), 1.0);

    Eigen::Vector3d aim = r;
    for (int i = 0; i < 3; ++i) {
        const double tg = std::min(aim.norm() / V, png_apn_tgo_max_s_);
        aim = r + vt_now * (aim.norm() / V) + 0.5 * acc * tg * tg;
    }
    if (aim.norm() < 1e-3) return false;
    const Eigen::Vector3d v_cmd = aim.normalized() * V;
    vx = (float)v_cmd(0);
    vy = (float)v_cmd(1);
    vz = (float)v_cmd(2);

    // 机头对准拦截方向，便于目标重新进入视场
    double yaw_err = std::atan2(aim(1), aim(0)) - yaw_;
    while (yaw_err >  M_PI) yaw_err -= 2.0 * M_PI;
    while (yaw_err < -M_PI) yaw_err += 2.0 * M_PI;
    yaw_rate = (float)std::max(-1.0, std::min(1.0, 2.0 * yaw_err));
    return true;
}

// ============================================================
//  统计记录 —— 写 CSV（仅在 PURSUIT 阶段调用）
//  使用 target_pos_stats_ 计算真实距离（导引算法不得调用此变量）
// ============================================================
void VisionPNG::save_stats_to_csv()
{
    // 延迟打开文件
    if (!csv_file_.is_open()) {
        csv_file_.open(csv_path_, std::ios::out);
        if (!csv_file_.is_open()) {
            RCLCPP_ERROR(get_logger(), "[统计] 无法打开 CSV 文件: %s", csv_path_.c_str());
            return;
        }
        csv_file_ << "time_s,"
                  << "self_x,self_y,self_z,"
                  << "target_x,target_y,target_z,"
                  << "dist_m,"
                  << "los_angle_v,los_angle_z,"
                  << "d_v_angle_v,d_v_angle_z,"
                  << "ex,ey,"
                  << "vx,vy,vz,"
                  << "detect_w,state\n";
        RCLCPP_INFO(get_logger(), "[统计] CSV 已创建: %s", csv_path_.c_str());
    }

    double ros_time = this->now().seconds();

    // 计算真实距离（统计用，导引不使用）
    float dist = -1.0f;
    bool just_reached = false; //标记是否在当前帧接触
    if (target_pos_ok_) {
        dist = (target_pos_stats_ - self_pos_stats_).norm();
        mission_.dist = dist;

        // 接近速度（GPS 约 5-10 Hz 更新，间隔 ≥ 0.2 s 才差分，避免噪声）
        const double t_rel = (this->now() - start_time_).seconds();
        if (mission_.prev_dist < 0) {
            mission_.prev_dist = dist;
            mission_.prev_dist_t = t_rel;
        } else if (t_rel - mission_.prev_dist_t >= 0.2) {
            mission_.closing_speed = (mission_.prev_dist - dist) / (t_rel - mission_.prev_dist_t);
            mission_.prev_dist = dist;
            mission_.prev_dist_t = t_rel;
        }

        // 更新最近接距离
        if ((double)dist < stats_.min_distance) {
            stats_.min_distance = (double)dist;
        }

        // GPS 接近判定：仅统计/日志，不改变导引状态（GPS ±1 m，不能用来判定接触；
        // 原来在这里切 CONTACT → 1 s 后悬停，会在真正接触前停止导引）
        if (dist < reach_radius_ && !stats_.contact_recorded) {
            stats_.contact_recorded   = true;
            stats_.contact_time = ros_time;
            mission_.t_contact = t_rel;
            just_reached = true; // 标记本帧
            const double speed = std::sqrt(vx_*vx_ + vy_*vy_ + vz_*vz_);
            std::ostringstream os;
            os << std::fixed << std::setprecision(2)
               << "GPS dist " << dist << " m < reach_radius " << reach_radius_
               << " m (stats only, guidance continues): speed=" << speed
               << " m/s closing=" << mission_.closing_speed << " m/s, "
               << (t_rel - mission_.t_lock) << " s and " << mission_.flown_pursuit_m
               << " m after lock";
            log_event(os.str());
        }
    }

    // 节流：每 10 帧（约 200ms @ 20Hz png_calculate）写一行，避免文件过大
    static int csv_counter = 0;
    csv_counter++;
    if ((csv_counter % 2 != 0) && !just_reached) {
            return; 
        }

    csv_file_ << std::fixed << std::setprecision(4)
              << ros_time << ","
              << self_pos_stats_(0) << "," << self_pos_stats_(1) << "," << -self_pos_stats_(2) << ","
              << target_pos_stats_(0) << "," << target_pos_stats_(1) << "," << -target_pos_stats_(2) << ","
              << dist << ","
              << LOS_angle_v_ << "," << LOS_angle_z_ << ","
              << d_v_angle_v_ << "," << d_v_angle_z_ << ","
              << ex_ << "," << ey_ << ","
              << vx_ << "," << vy_ << "," << vz_ << ","
              << detect_w_ << ","
              << static_cast<int>(state_) << "\n";
    csv_file_.flush();
}

// ============================================================
//  PX4 发布辅助函数
// ============================================================
// arm / offboard 指令：只在 vehicle_status 显示尚未 armed / 非 offboard 时发送，并限制为 2 Hz。
// 原来每个控制周期（200 Hz）都发，PX4 的 vehicle_command_ack 队列溢出（实测 5833 条 "ack lost"）
void VisionPNG::ensure_armed_offboard()
{
    if (armed_ && offboard_active_) return;
    const auto now = this->now();
    if ((now - last_cmd_sent_).seconds() < 0.5) return;
    last_cmd_sent_ = now;
    if (!armed_)
        publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
    if (!offboard_active_)
        publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
}

void VisionPNG::publish_offboard_position_mode()
{
    OffboardControlMode msg{};
    msg.position  = true;
    msg.velocity  = false;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    offboard_pub_->publish(msg);
}

void VisionPNG::publish_offboard_velocity_mode()
{
    OffboardControlMode msg{};
    msg.position  = false;
    msg.velocity  = true;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    offboard_pub_->publish(msg);
}

void VisionPNG::publish_position_setpoint(float x, float y, float z, float yaw)
{
    cmd_mode_ = "position";
    cmd_x_ = x; cmd_y_ = y; cmd_z_ = z;
    TrajectorySetpoint msg{};
    msg.position  = {x, y, z};
    msg.yaw       = std::isnan(yaw) ? (float)yaw_ : yaw;   // NaN: follow the current heading
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    traj_pub_->publish(msg);
}

void VisionPNG::publish_velocity_setpoint(float vx, float vy, float vz, float yaw_rate)
{
    // 加速度限幅：速度指令阶跃时 PX4 以 MPC_ACC_HOR=8 m/s² 加速，机体前倾 ~40°，相机随之下倾，
    // 目标从画面上沿飞出（实测 200 px/帧，近距离丢锁中 ~40% 属于此类）。限制为 max_accel，
    // 倾角 ≈ atan(a/g)，4 m/s² ≈ 22°，接近相机半垂直视场
    const auto now = this->now();
    if (cmd_mode_ != "velocity" || !sp_slew_init_) {
        sp_v_ = Eigen::Vector3f(vx_, vy_, vz_);   // 从位置模式切入：从实测速度开始
        sp_slew_init_ = true;
        sp_a_lat_.setZero();
    } else if (max_accel_ > 0.0) {
        const double dt = std::clamp((now - last_sp_time_).seconds(), 0.0, 0.05);
        Eigen::Vector3f dv = Eigen::Vector3f(vx, vy, vz) - sp_v_;
        // 近距离（追踪 / 末段）放宽：PNG 横向修正需求超过 4 m/s²，速度跟不上指令，
        // 横向偏差在最后 1.5 s 从 0.3 m 增到 1.6 m（run 20261031_134800）
        const bool close = (state_ == VpngState::PURSUIT) && is_close();
        const double acc = close ? std::max(max_accel_, max_accel_close_) : max_accel_;
        const float lim = (float)(acc * dt);
        // Along-track (speed change: forward tilt, camera tips down) and cross-track (turning
        // towards the LOS) budgets are separate. With one budget the acceleration to 83 m/s used all
        // of it, the direction trailed the LOS by 5-10 deg and the pursuer passed 1.5-2.8 m under a
        // stationary target (run 20261101_082809)
        const float sp_norm = sp_v_.norm();
        if (max_accel_lat_ > 0.0 && sp_norm > 1.0f) {
            const Eigen::Vector3f u = sp_v_ / sp_norm;
            float along = dv.dot(u);
            Eigen::Vector3f perp = dv - along * u;
            along = std::clamp(along, -lim, lim);
            const float lim_lat = (float)(std::max(acc, max_accel_lat_) * dt);
            if (perp.norm() > lim_lat) perp *= lim_lat / perp.norm();
            // Jerk limit on the cross-track acceleration: a step to the full budget rolled the
            // pursuer 0.7 -> 8.8 deg in 40 ms, the image jumped 77 px in one frame and the detector
            // lost the target at 8.6 m (run 20261101_084355)
            const double jerk = (max_jerk_lat_boost_ > 0.0 && state_ == VpngState::PURSUIT && in_boost())
                                ? max_jerk_lat_boost_ : max_jerk_lat_;
            if (jerk > 0.0 && dt > 1e-4) {
                const Eigen::Vector3f a_lat = perp / (float)dt;
                Eigen::Vector3f da = a_lat - sp_a_lat_;
                const float jlim = (float)(jerk * dt);
                if (da.norm() > jlim) da *= jlim / da.norm();
                sp_a_lat_ += da;
                // keep it perpendicular to the current direction
                sp_a_lat_ -= sp_a_lat_.dot(u) * u;
                perp = sp_a_lat_ * (float)dt;
            }
            dv = along * u + perp;
        } else if (dv.norm() > lim) {
            dv *= lim / dv.norm();
        }
        sp_v_ += dv;
    } else {
        sp_v_ = Eigen::Vector3f(vx, vy, vz);
    }
    last_sp_time_ = now;
    vx = sp_v_(0); vy = sp_v_(1); vz = sp_v_(2);

    // 最低高度保护（NED：vz > 0 为下降）。离 min_altitude_ 越近允许的下降速度越小，
    // 低于 min_altitude_ 时 max_descent < 0 → 强制上升。原实测追踪中降到 0.28 m
    const float alt = agl();
    const float max_descent = (float)(alt_floor_gain_ * (alt - min_altitude_));
    vz = std::min(vz, max_descent);
    sp_v_(2) = vz;   // 限幅后的值作为下一周期起点

    cmd_mode_ = "velocity";
    cmd_vx_ = vx; cmd_vy_ = vy; cmd_vz_ = vz; cmd_yaw_rate_ = yaw_rate;
    TrajectorySetpoint msg{};
    msg.position  = {std::nanf(""), std::nanf(""), std::nanf("")};
    msg.velocity  = {vx, vy, vz};
    msg.yaw       = std::nanf("");
    msg.yawspeed  = yaw_rate;
    msg.timestamp = get_clock()->now().nanoseconds() / 1000;
    traj_pub_->publish(msg);
}

void VisionPNG::publish_vehicle_command(uint16_t command, float p1, float p2)
{
    if (target_system_ == 0) {   // system id not known yet (no vehicle_status): the command would be dropped
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "vehicle_command %u not sent: PX4 system id unknown (no vehicle_status_v1)", command);
        return;
    }
    VehicleCommand msg{};
    msg.param1           = p1;
    msg.param2           = p2;
    msg.command          = command;
    msg.target_system    = target_system_;   // from vehicle_status.system_id (FC MAV_SYS_ID)
    msg.target_component = 1;
    msg.source_system    = 1;
    msg.source_component = 1;
    msg.from_external    = true;
    msg.timestamp        = get_clock()->now().nanoseconds() / 1000;
    cmd_pub_->publish(msg);
}

// ============================================================
//  main
// ============================================================
int main(int argc, char* argv[])
{
    setvbuf(stdout, NULL, _IONBF, BUFSIZ);
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VisionPNG>());
    rclcpp::shutdown();
    return 0;
}
