//
// Created by verse on 24-10-9.
//
#include "uav_topic_subscrib.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <sstream>
#include <vector>
#include <cmath>
#include <memory>

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace {

constexpr int kYoloInputPx = 640;   // = DetectorConfig input size set in initTensorRT

const char* status_name(uint8_t s)
{
    switch (s) {
    case uav_common_msg::msg::RectMsg::STATUS_SEARCHING: return "SEARCHING";
    case uav_common_msg::msg::RectMsg::STATUS_CANDIDATE: return "CANDIDATE";
    case uav_common_msg::msg::RectMsg::STATUS_LOCKED:    return "LOCKED";
    case uav_common_msg::msg::RectMsg::STATUS_NO_CAMERA: return "NO_CAMERA";
    case uav_common_msg::msg::RectMsg::STATUS_LOST:      return "LOST";
    }
    return "?";
}

// 墙钟时间 HH:MM:SS.mmm，便于和其它节点日志对齐
std::string wall_clock()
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

std::string rect_str(const cv::Rect& r)
{
    std::ostringstream os;
    os << "[x=" << r.x << " y=" << r.y << " w=" << r.width << " h=" << r.height << "]";
    return os.str();
}

double ms_since(int64 tick)
{
    return ((double)cv::getTickCount() - (double)tick) * 1000.0 / cv::getTickFrequency();
}

}  // namespace

void UavTopicSubscrib::initTensorRT()
{
    if (detector_backend_ == "aerial") {
        AerialDetectorConfig ac;
        ac.modelPath = aerial_model_path_;
        ac.imgsz = kYoloInputPx;
        ac.conf = float(aerial_conf_);
        ac.iou = float(aerial_iou_);
        ac.classNames = aerial_class_names_;
        ac.dronePctMin = float(aerial_drone_pct_min_);
        ac.uncertainPctMin = float(aerial_uncertain_pct_min_);
        ac.useTensorRT = yolo_use_tensorrt_;
        ac.useCUDA = yolo_use_cuda_;
        if (yolo_use_tensorrt_) {
            std::error_code ec;
            std::filesystem::create_directories(yolo_trt_cache_dir_, ec);
            ac.trtCacheDir = ec ? std::string() : yolo_trt_cache_dir_;
        }
        try {
            RCLCPP_INFO(this->get_logger(), "Initializing AerialDetector from: %s", ac.modelPath.c_str());
            aerial_detector_ = std::make_unique<AerialDetector>(ac);
            // ROI / tile crops are built for a 640 input (kYoloInputPx)
            if (aerial_detector_->input_width() != kYoloInputPx || aerial_detector_->input_height() != kYoloInputPx) {
                log_event("ERROR: aerial model input " + std::to_string(aerial_detector_->input_width()) + "x" +
                          std::to_string(aerial_detector_->input_height()) + ", the ROI pipeline needs " +
                          std::to_string(kYoloInputPx) + ": export with imgsz=640 (aerial/export_onnx.py)");
                aerial_detector_.reset();
            } else {
                std::ostringstream os;
                os << "AerialDetector loaded: " << aerial_model_path_ << " | provider=" << aerial_detector_->provider()
                   << " input=" << aerial_detector_->input_width() << "x" << aerial_detector_->input_height()
                   << " output=" << aerial_detector_->output_shape()
                   << (aerial_detector_->end2end() ? " (end-to-end)" : " (raw + NMS)")
                   << " conf=" << aerial_conf_ << " target_classes=";
                for (size_t i = 0; i < aerial_target_classes_.size(); ++i)
                    os << (i ? "," : "") << aerial_target_classes_[i];
                log_event(os.str());
                // first Run() builds / loads the TensorRT engine: keep it out of the first live frame
                cv::Mat dummy(kYoloInputPx, kYoloInputPx, CV_8UC3, cv::Scalar(114, 114, 114));
                std::ostringstream ws;
                ws << "AerialDetector warm-up, ms:";
                for (int i = 0; i < 3; ++i) {
                    const int64 t = cv::getTickCount();
                    aerial_detector_->detect(dummy);
                    ws << ' ' << std::fixed << std::setprecision(1) << ms_since(t);
                }
                log_event(ws.str());
            }
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to initialize AerialDetector: %s", e.what());
            log_event(std::string("ERROR: AerialDetector failed to load: ") + e.what());
        }
    }

    if (detector_backend_ == "yolo") {
        // 配置并初始化 YOLO 检测器
        DetectorConfig config;
        config.modelPath = yolo_model_path_;
        // 检测器内部阈值取最低的使用阈值，各状态再按自己的阈值过滤
        config.confThreshold = float(std::min(det_conf_thresh_, det_track_thresh_));
        config.iouThreshold = 0.45f;
        config.inputWidth = 640;
        config.inputHeight = 640;
        config.useTensorRT = yolo_use_tensorrt_;
        if (yolo_use_tensorrt_) {
            std::error_code ec;
            std::filesystem::create_directories(yolo_trt_cache_dir_, ec);
            config.trtCacheDir = ec ? std::string() : yolo_trt_cache_dir_;
        }

        try {
            RCLCPP_INFO(this->get_logger(), "Initializing YOLO Detector from: %s", config.modelPath.c_str());
            yolo_detector_ = std::make_unique<YoloDetector>(config);
            RCLCPP_INFO(this->get_logger(), "YOLO Detector Initialized Successfully.");
            log_event("YOLO loaded: " + yolo_model_path_ + " | provider=" + yolo_detector_->provider() +
                      " format=" + (yolo_detector_->format() == YoloFormat::YOLOV8 ? "yolov8/11" : "yolov5"));
        } catch (const std::exception& e) {
            RCLCPP_ERROR(this->get_logger(), "Failed to initialize YOLO Detector: %s", e.what());
        }
    }

    if (sot_enable_) {
        const std::string dir =
            ament_index_cpp::get_package_share_directory("uav_vision_dectect") + "/model/light_track/";
        try {
            // LightTrack 构造函数自己加 ".onnx"
            sot_ = std::make_unique<LightTrack>((dir + "lighttrack_init").c_str(),
                                                (dir + "lighttrack_update").c_str(), yolo_use_cuda_);
            log_event("LightTrack loaded: bridging YOLO misses while tracking");
            // The first update call took 170-205 ms (CUDA provider lazy setup). YOLO sees the target in
            // every frame far away, so that first call came at the first YOLO miss, i.e. at 3-10 m in
            // the terminal phase: ~6 m flown blind and the track lost (all runs 20261101_175710-183338)
            const std::vector<double> ms = sot_->warmup(3);
            std::ostringstream os;
            os << "LightTrack warm-up, update ms:";
            for (double v : ms) os << ' ' << std::fixed << std::setprecision(1) << v;
            log_event(os.str());
        } catch (const std::exception& e) {
            log_event(std::string("WARNING: LightTrack failed to load, YOLO only: ") + e.what());
            sot_.reset();
        }
    }

    if (verifier_enable_) {
        try {
            verifier_ = std::make_unique<TargetVerifier>(verifier_model_);
            log_event("target verifier loaded: " + verifier_model_);
            // Same lazy first-run cost as LightTrack; keep it out of the first live check
            cv::Mat dummy(256, 256, CV_8UC3, cv::Scalar(128, 128, 128));
            for (int i = 0; i < 2; ++i) verifier_->logit(dummy, cv::Rect(112, 116, 32, 24));
        } catch (const std::exception& e) {
            log_event(std::string("WARNING: target verifier failed to load, boxes not verified: ") + e.what());
            verifier_.reset();
        }
    }

    if (refiner_enable_ && kf3d_enable_) {
        try {
            refiner_ = std::make_unique<MotionRefiner>(refiner_model_);
            log_event("motion refiner loaded: " + refiner_model_);
        } catch (const std::exception& e) {
            log_event(std::string("WARNING: motion refiner failed to load, 3D prediction unrefined: ") + e.what());
            refiner_.reset();
        }
    }
}

// true: accept the box (verifier off, box too small for it, or logit >= verifier_thresh)
bool UavTopicSubscrib::verify(const cv::Mat& frame, const cv::Rect& box)
{
    if (!verifier_ || std::max(box.width, box.height) < verifier_min_px_) return true;
    verifier_logit_ = verifier_->logit(frame, box);
    verifier_box_ = box;
    const bool ok = verifier_logit_ >= verifier_thresh_;
    verifier_checked_ = ok ? 1 : 2;
    return ok;
}

// 用 YOLO 检测框重建 LightTrack 模板
void UavTopicSubscrib::sot_init(const cv::Mat& frame, const cv::Rect& box)
{
    if (!sot_) return;
    Bbox b{float(box.x), float(box.y), float(box.x + box.width), float(box.y + box.height)};
    sot_->init(frame.data, b, frame.rows, frame.cols);
    sot_ref_size_ = box.size();
    // Growth rate from the Kalman filter before any LightTrack box of this bridge is fed to it
    sot_ref_rate_ = state_ == TrackState::NONE ? 0.0 : kf_lograte();
    sot_ref_stamp_ = frame_stamp_s_;
    sot_fail_ = 0;
    sot_ready_ = true;
}

// YOLO 漏检时的 LightTrack 观测。从卡尔曼预测（已做自身旋转补偿）开始搜索；
// 分数、峰值跳变、与预测的距离、尺寸变化任一不满足即拒绝
bool UavTopicSubscrib::sot_track(const cv::Mat& frame, const cv::Rect& pred, double gate, Detection& out)
{
    sot_score_ = 0.0f;
    if (!sot_ || !sot_ready_) return false;
    sot_->target_pos = cv::Point(pred.x + pred.width / 2, pred.y + pred.height / 2);
    // Search at the predicted scale: LightTrack's own size update is damped (lr) and trailed a
    // closing target (18 px box on a 42 px target, run 20261101_062614)
    sot_->target_sz = cv::Point2f(float(pred.width), float(pred.height));
    sot_->track(frame.data);
    sot_score_ = sot_->track_score;
    const bool jump = sot_->target_pos_change();
    const int w = int(std::lround(sot_->target_sz.x)), h = int(std::lround(sot_->target_sz.y));
    const cv::Rect raw(sot_->target_pos.x - w / 2, sot_->target_pos.y - h / 2, w, h);
    const cv::Rect box = raw & cv::Rect(0, 0, frame.cols, frame.rows);
    if (jump || sot_score_ < sot_min_score_ || box.area() <= 0) return false;
    // Clipped by the frame edge: LightTrack held a 40x8 strip on the bottom edge with score 0.95
    // while the target was out of view (run 20261031_183637)
    if (box != raw) return false;
    const double a0 = double(std::max(1, sot_ref_size_.width)) / std::max(1, sot_ref_size_.height);
    const double a1 = double(box.width) / std::max(1, box.height);
    if (a1 / a0 > sot_max_aspect_change_ || a0 / a1 > sot_max_aspect_change_) return false;
    if (center_dist(box, pred) > gate) return false;
    const double area_ratio = double(box.area()) / std::max(1, pred.area());
    if (area_ratio > 2.5 || area_ratio < 0.4) return false;
    // Size relative to the YOLO box of the template: bounds the drift over the whole bridge
    const double size_ratio = double(std::max(box.width, box.height)) /
                              std::max(1, std::max(sot_ref_size_.width, sot_ref_size_.height));
    // Closing in: allow the growth predicted by the template-time rate (YOLO-fed, not by this bridge)
    const double expected = sot_ref_rate_ > 0.0
        ? std::exp(sot_ref_rate_ * std::max(0.0, frame_stamp_s_ - sot_ref_stamp_)) : 1.0;
    const double max_growth = std::clamp(sot_max_growth_ * expected, sot_max_growth_,
                                         std::max(sot_max_growth_, sot_max_growth_closing_));
    if (size_ratio > max_growth || size_ratio < 1.0 / sot_max_growth_) return false;
    if (box.width > sot_max_box_frac_ * frame.cols || box.height > sot_max_box_frac_ * frame.rows) return false;
    out.box = box;
    out.conf = float(sot_conf_);
    out.classId = 0;
    return true;
}

UavTopicSubscrib::~UavTopicSubscrib()
{
    if (uav_detect_result_thread_.joinable()) {
        uav_detect_result_thread_.join();
    }
    if (aerial_detector_) {
        std::ostringstream os;
        os << "non-target detections (whole run):";
        for (size_t i = 0; i < other_class_counts_.size(); ++i)
            os << ' ' << (i < aerial_class_names_.size() ? aerial_class_names_[i] : std::to_string(i))
               << '=' << other_class_counts_[i];
        log_event(os.str());
        log_event("verdicts (all detections, whole run): DRONE=" + std::to_string(verdict_counts_[0]) +
                  " NOANIQ=" + std::to_string(verdict_counts_[1]) + " DRONE_EMAS=" + std::to_string(verdict_counts_[2]));
    }
    dets_csv_.flush();
    log_event("detector node stopped");
}

UavTopicSubscrib::UavTopicSubscrib() : Node("uav_vision_dectect"), kf_(8, 4, 0, CV_32F)
{
    start_time_ = this->now();

    // 模型路径参数，默认指向随包安装的 share/uav_vision_dectect/model/
    const std::string model_dir =
        ament_index_cpp::get_package_share_directory("uav_vision_dectect") + "/model";
    // poligon_ft_v2: GDUT_UAV fine-tuned 2 epochs on ~/yolo_retrain/data_v2 (Poligon crops, many close
    // targets). Offline on rendered frames (learning/eval_close_range.py), with roi_max_target_px 48:
    // 1.8-16 m 45% -> 97% (150+ px targets 0-2% -> 96%), 16-80 m 48% -> 97%. GDUT_UAV.onnx is kept.
    yolo_model_path_ = this->declare_parameter(
        "yolo_model_path", model_dir + "/yolov5/poligon_ft_v2.onnx");
    // TensorRT FP16 (CUDA fallback). Engine cache: first start builds it (1-3 min), later starts load it
    yolo_use_tensorrt_ = this->declare_parameter("yolo_use_tensorrt", true);
    // false: skip the CUDA provider (CPU-only boards such as the Raspberry Pi; also skips TensorRT)
    yolo_use_cuda_ = this->declare_parameter("yolo_use_cuda", true);
    if (!yolo_use_cuda_) yolo_use_tensorrt_ = false;
    image_topic_ = this->declare_parameter("image_topic", image_topic_);
    {
        const char* home = std::getenv("HOME");
        yolo_trt_cache_dir_ = this->declare_parameter(
            "yolo_trt_cache_dir", std::string(home ? home : "/tmp") + "/.cache/uav_vision_dectect/trt");
    }
    // Detector backend (config/params.yaml): aerial = aerial_s_v1 (YOLO26s, 4 classes), yolo = the model above
    detector_backend_ = this->declare_parameter("detector_backend", detector_backend_);
    if (detector_backend_ != "aerial" && detector_backend_ != "yolo") {
        RCLCPP_ERROR(this->get_logger(), "detector_backend '%s' unknown, using aerial", detector_backend_.c_str());
        detector_backend_ = "aerial";
    }
    aerial_model_path_ = this->declare_parameter("aerial_model_path", std::string(""));
    if (aerial_model_path_.empty()) aerial_model_path_ = model_dir + "/aerial/aerial_s_v1.onnx";
    aerial_conf_ = this->declare_parameter("aerial_conf", aerial_conf_);
    aerial_iou_ = this->declare_parameter("aerial_iou", aerial_iou_);
    aerial_class_names_ = this->declare_parameter("aerial_class_names", aerial_class_names_);
    aerial_target_classes_ = this->declare_parameter("aerial_target_classes", aerial_target_classes_);
    // verdict label only (DRONE / NOANIQ / DRONE EMAS in logs and overlay); filtering is unchanged
    aerial_drone_pct_min_ = this->declare_parameter("aerial_drone_pct_min", aerial_drone_pct_min_);
    aerial_uncertain_pct_min_ = this->declare_parameter("aerial_uncertain_pct_min", aerial_uncertain_pct_min_);
    this->declare_parameter("aerial_pt_path", std::string(""));    // Python AerialDetector only
    this->declare_parameter("aerial_imgsz", int64_t(kYoloInputPx));  // the ONNX input size is used
    other_class_counts_.assign(aerial_class_names_.size(), 0);
    // headless=true：不弹 OpenCV 窗口，改为发布标注图像到 /camera_detect_image
    headless_ = this->declare_parameter("headless", false);

    det_conf_thresh_        = this->declare_parameter("det_conf_thresh", det_conf_thresh_);
    det_init_thresh_        = this->declare_parameter("det_init_thresh", det_init_thresh_);
    det_track_thresh_       = this->declare_parameter("det_track_thresh", det_track_thresh_);
    sot_enable_             = this->declare_parameter("sot_enable", sot_enable_);
    sot_min_score_          = this->declare_parameter("sot_min_score", sot_min_score_);
    sot_template_thresh_    = this->declare_parameter("sot_template_thresh", sot_template_thresh_);
    sot_max_frames_         = this->declare_parameter("sot_max_frames", sot_max_frames_);
    sot_conf_               = this->declare_parameter("sot_conf", sot_conf_);
    sot_max_growth_         = this->declare_parameter("sot_max_growth", sot_max_growth_);
    sot_max_growth_closing_ = this->declare_parameter("sot_max_growth_closing", sot_max_growth_closing_);
    sot_retry_frames_       = this->declare_parameter("sot_retry_frames", sot_retry_frames_);
    sot_retry_min_px_       = this->declare_parameter("sot_retry_min_px", sot_retry_min_px_);
    recover_gate_factor_    = this->declare_parameter("recover_gate_factor", recover_gate_factor_);
    recover_conf_           = this->declare_parameter("recover_conf", recover_conf_);
    image_latency_s_        = this->declare_parameter("image_latency_s", image_latency_s_);
    sot_max_box_frac_       = this->declare_parameter("sot_max_box_frac", sot_max_box_frac_);
    det_max_box_frac_       = this->declare_parameter("det_max_box_frac", det_max_box_frac_);
    det_tile_artifact_px_   = int(this->declare_parameter("det_tile_artifact_px", det_tile_artifact_px_));
    dump_dir_               = this->declare_parameter("dump_dir", dump_dir_);
    dump_stride_            = std::max(1, int(this->declare_parameter("dump_stride", dump_stride_)));
    roi_base_               = this->declare_parameter("roi_base", roi_base_);
    roi_per_miss_           = this->declare_parameter("roi_per_miss", roi_per_miss_);
    roi_min_px_             = this->declare_parameter("roi_min_px", roi_min_px_);
    roi_max_target_px_      = this->declare_parameter("roi_max_target_px", roi_max_target_px_);
    search_full_frame_      = this->declare_parameter("search_full_frame", search_full_frame_);
    search_downscale_       = std::clamp(this->declare_parameter("search_downscale", search_downscale_), 0.0, 1.0);
    gate_factor_            = this->declare_parameter("gate_factor", gate_factor_);
    gate_min_px_            = this->declare_parameter("gate_min_px", gate_min_px_);
    gate_max_px_            = this->declare_parameter("gate_max_px", gate_max_px_);
    match_max_size_ratio_   = this->declare_parameter("match_max_size_ratio", match_max_size_ratio_);
    match_size_tol_px_      = this->declare_parameter("match_size_tol_px", match_size_tol_px_);
    sot_max_aspect_change_  = this->declare_parameter("sot_max_aspect_change", sot_max_aspect_change_);
    search_mode_            = this->declare_parameter("search_mode", search_mode_);
    search_tile_px_         = this->declare_parameter("search_tile_px", search_tile_px_);
    search_tile_overlap_    = this->declare_parameter("search_tile_overlap", search_tile_overlap_);
    search_tiles_per_frame_ = std::max(1, int(this->declare_parameter("search_tiles_per_frame", search_tiles_per_frame_)));
    lost_max_misses_        = this->declare_parameter("lost_max_misses", lost_max_misses_);
    search_max_misses_      = this->declare_parameter("search_max_misses", search_max_misses_);
    reacq_confirm_hits_     = this->declare_parameter("reacq_confirm_hits", reacq_confirm_hits_);
    reacq_window_           = this->declare_parameter("reacq_window", reacq_window_);
    reacq_max_misses_       = this->declare_parameter("reacq_max_misses", reacq_max_misses_);
    reacq_window_s_         = this->declare_parameter("reacq_window_s", reacq_window_s_);
    reacq_max_miss_s_       = this->declare_parameter("reacq_max_miss_s", reacq_max_miss_s_);
    reacq_first_miss_s_     = this->declare_parameter("reacq_first_miss_s", reacq_first_miss_s_);
    reacq_weak_weight_      = std::clamp(this->declare_parameter("reacq_weak_weight", reacq_weak_weight_), 0.0, 1.0);
    kf_accel_pos_           = this->declare_parameter("kf_accel_pos", kf_accel_pos_);
    kf_accel_logsize_       = this->declare_parameter("kf_accel_logsize", kf_accel_logsize_);
    kf_accel_size_          = this->declare_parameter("kf_accel_size", kf_accel_size_);
    kf_init_lograte_std_    = this->declare_parameter("kf_init_lograte_std", kf_init_lograte_std_);
    kf_max_lograte_         = this->declare_parameter("kf_max_lograte", kf_max_lograte_);
    kf_meas_px_             = this->declare_parameter("kf_meas_px", kf_meas_px_);
    kf_meas_small_px_       = this->declare_parameter("kf_meas_small_px", kf_meas_small_px_);
    kf_init_pos_std_        = this->declare_parameter("kf_init_pos_std", kf_init_pos_std_);
    kf_init_vel_std_        = this->declare_parameter("kf_init_vel_std", kf_init_vel_std_);
    max_dt_s_               = this->declare_parameter("max_dt_s", max_dt_s_);
    stale_timeout_s_        = this->declare_parameter("stale_timeout_s", stale_timeout_s_);
    kf_max_vel_px_          = this->declare_parameter("kf_max_vel_px", kf_max_vel_px_);
    kf_max_vel_size_        = this->declare_parameter("kf_max_vel_size", kf_max_vel_size_);
    ego_comp_               = this->declare_parameter("ego_comp", ego_comp_);
    focal_length_           = this->declare_parameter("focal_length", focal_length_);
    camera_pitch_deg_       = this->declare_parameter("camera_pitch_deg", camera_pitch_deg_);
    ego_frame_margin_       = this->declare_parameter("ego_frame_margin", ego_frame_margin_);
    ego_max_shift_px_       = this->declare_parameter("ego_max_shift_px", ego_max_shift_px_);
    odom_topic_             = this->declare_parameter("odom_topic", odom_topic_);
    kf3d_enable_                         = this->declare_parameter("kf3d_enable", kf3d_enable_);
    kf3d_params_.accel_std               = this->declare_parameter("kf3d_accel_std", kf3d_params_.accel_std);
    kf3d_params_.range_rel_std           = this->declare_parameter("kf3d_range_rel_std", kf3d_params_.range_rel_std);
    kf3d_params_.init_vel_std            = this->declare_parameter("kf3d_init_vel_std", kf3d_params_.init_vel_std);
    kf3d_params_.target_width            = this->declare_parameter("kf3d_target_width", kf3d_params_.target_width);
    kf3d_params_.min_box_px              = this->declare_parameter("kf3d_min_box_px", kf3d_params_.min_box_px);
    kf3d_min_updates_                    = this->declare_parameter("kf3d_min_updates", kf3d_min_updates_);
    kf3d_singer_enable_                  = this->declare_parameter("kf3d_singer_enable", kf3d_singer_enable_);
    kf3d_s_params_                       = kf3d_params_;
    kf3d_s_params_.singer                = true;
    kf3d_s_params_.singer_tau_s          = this->declare_parameter("kf3d_singer_tau_s", kf3d_s_params_.singer_tau_s);
    kf3d_s_params_.singer_accel_std      = this->declare_parameter("kf3d_singer_accel_std", kf3d_s_params_.singer_accel_std);
    kf3d_s_params_.init_acc_std          = this->declare_parameter("kf3d_singer_init_acc_std", kf3d_s_params_.init_acc_std);
    kf3d_select_ema_                     = this->declare_parameter("kf3d_select_ema", kf3d_select_ema_);
    verifier_enable_        = this->declare_parameter("verifier_enable", verifier_enable_);
    verifier_model_         = this->declare_parameter("verifier_model", model_dir + "/verifier/verifier.onnx");
    verifier_thresh_        = this->declare_parameter("verifier_thresh", verifier_thresh_);
    verifier_min_px_        = this->declare_parameter("verifier_min_px", verifier_min_px_);
    refiner_enable_         = this->declare_parameter("refiner_enable", refiner_enable_);
    refiner_model_          = this->declare_parameter("refiner_model", model_dir + "/refiner/refiner.onnx");
    if (kf3d_enable_ && !ego_comp_) {
        // the 3D filter needs the own pose, which is only subscribed with ego_comp
        kf3d_enable_ = false;
    }

    // 日志目录：空 = ~/ros2_ws/logs/uav_vision_dectect/
    log_dir_ = this->declare_parameter("log_dir", std::string(""));
    if (log_dir_.empty()) {
        const char* home = std::getenv("HOME");
        log_dir_ = std::string(home ? home : ".") + "/ros2_ws/logs/uav_vision_dectect";
    }
    std::error_code ec;
    std::filesystem::create_directories(log_dir_, ec);
    events_log_.open(log_dir_ + "/detector_events.log", std::ios::out | std::ios::app);
    frames_csv_.open(log_dir_ + "/detector_frames.csv", std::ios::out);
    // state: 航迹状态；status: 发布的 RectMsg 状态；x..h: 发布的框（卡尔曼 statePost）；
    // det: 本帧是否有匹配检测；roi_*: 跟踪搜索区域（整图搜索时为 -1）；areas: 本帧 YOLO 推理次数；
    // innov_px: 匹配检测中心与预测中心的距离
    // ego_dx/ego_dy: 本帧按自身旋转对航迹中心做的平移，px
    // kf_x/kf_y: 卡尔曼中心（SEARCH 也记录，x/y 此时为 -1）；ego_skip: 0 正常 1 中心在画面外 2 平移超限
    frames_csv_ << "t_s,frame,state,status,score,x,y,w,h,det,missed,yolo_ms,total_ms,dt_ms,"
                   "roi_x,roi_y,roi_w,roi_h,areas,kf_vx,kf_vy,innov_px,ego_dx,ego_dy,"
                   "kf_x,kf_y,ego_skip,src,sot_score,img_stamp,n_dets,det_x,det_y,det_w,det_h,"
                   "pred_x,pred_y,pred_w,pred_h,t_img,own_ok,own_n,own_e,own_d,own_vn,own_ve,own_vd,"
                   "qw,qx,qy,qz,pred2_x,pred2_y,pred3_x,pred3_y,use3,kf3_n,kf3_range,ema2,ema3,"
                   "kf3_n_pos,kf3_e_pos,kf3_d_pos,kf3_vn,kf3_ve,kf3_vd,ver_checked,ver_logit,ver_x,ver_y,ver_w,ver_h,ref_du,ref_dv,"
                   "backend,det_cls,n_other,other_cls,other_conf,"
                   "drone_pct,top_other_class,top_other_pct,verdict\n";
    // drone_pct..verdict: scores of the matched detection (src 1, aerial backend), -1 / "" otherwise
    // detector_dets.csv: every backend detection of every frame (detector conf floor only, before the
    // class / det_*_thresh filters); matched = the box the tracker took this frame
    dets_csv_.open(log_dir_ + "/detector_dets.csv", std::ios::out);
    dets_csv_ << "frame,t_s,img_stamp,state,cls,conf,x,y,w,h,drone_pct,top_other_class,top_other_pct,verdict,matched\n";
    // backend: aerial / yolo; det_cls: class of the matched detection; n_other / other_cls / other_conf:
    // non-target detections this frame (count, class and confidence of the strongest)
    // pred_*: the prediction used (2D or 3D, use3); pred2_*/pred3_*: both; ver_checked 0/1 pass/2 reject
    // pred_*: prediction used for matching this frame; own_*: odometry at capture (NED, FRD->NED q)
    // src: 0 无观测，1 YOLO，2 LightTrack

    if (!dump_dir_.empty()) {
        std::filesystem::create_directories(dump_dir_ + "/images", ec);
        dump_csv_.open(dump_dir_ + "/dump.csv", std::ios::out | std::ios::app);
        dump_csv_ << "image,stamp,state,src,score,x,y,w,h\n";
    }

    std::ostringstream params;
    params << "detector node started | detector_backend=" << detector_backend_
           << " aerial_model_path=" << aerial_model_path_ << " aerial_conf=" << aerial_conf_
           << " det_conf_thresh=" << det_conf_thresh_
           << " det_init_thresh=" << det_init_thresh_ << " det_track_thresh=" << det_track_thresh_
           << " sot_enable=" << sot_enable_ << " sot_min_score=" << sot_min_score_
           << " sot_max_frames=" << sot_max_frames_
           << " sot_max_growth=" << sot_max_growth_ << " sot_max_growth_closing=" << sot_max_growth_closing_
           << " sot_retry_frames=" << sot_retry_frames_ << " sot_retry_min_px=" << sot_retry_min_px_
           << " recover_gate_factor=" << recover_gate_factor_ << " recover_conf=" << recover_conf_
           << " image_latency_s=" << image_latency_s_ << " sot_max_box_frac=" << sot_max_box_frac_ << " det_max_box_frac=" << det_max_box_frac_ << " det_tile_artifact_px=" << det_tile_artifact_px_
           << " roi_base=" << roi_base_ << " roi_per_miss=" << roi_per_miss_ << " roi_min_px=" << roi_min_px_
           << " roi_max_target_px=" << roi_max_target_px_ << " search_full_frame=" << search_full_frame_ << " search_downscale=" << search_downscale_
           << " gate_factor=" << gate_factor_ << " gate_min_px=" << gate_min_px_ << " gate_max_px=" << gate_max_px_
           << " match_max_size_ratio=" << match_max_size_ratio_ << " match_size_tol_px=" << match_size_tol_px_
           << " sot_max_aspect_change=" << sot_max_aspect_change_
           << " search_mode=" << search_mode_ << " search_tile_px=" << search_tile_px_
           << " search_tile_overlap=" << search_tile_overlap_
           << " search_tiles_per_frame=" << search_tiles_per_frame_
           << " lost_max_misses=" << lost_max_misses_ << " search_max_misses=" << search_max_misses_
           << " reacq_confirm_hits=" << reacq_confirm_hits_ << " reacq_window=" << reacq_window_
           << " reacq_max_misses=" << reacq_max_misses_ << " reacq_window_s=" << reacq_window_s_
           << " reacq_max_miss_s=" << reacq_max_miss_s_
           << " reacq_first_miss_s=" << reacq_first_miss_s_ << " reacq_weak_weight=" << reacq_weak_weight_
           << " kf_accel_pos=" << kf_accel_pos_ << " kf_accel_size=" << kf_accel_size_
           << " kf_accel_logsize=" << kf_accel_logsize_
           << " kf_init_lograte_std=" << kf_init_lograte_std_ << " kf_max_lograte=" << kf_max_lograte_
           << " kf_meas_px=" << kf_meas_px_ << " kf_meas_small_px=" << kf_meas_small_px_
           << " kf_init_pos_std=" << kf_init_pos_std_ << " kf_init_vel_std=" << kf_init_vel_std_
           << " max_dt_s=" << max_dt_s_ << " stale_timeout_s=" << stale_timeout_s_
           << " kf_max_vel_px=" << kf_max_vel_px_ << " kf_max_vel_size=" << kf_max_vel_size_
           << " ego_comp=" << ego_comp_ << " image_topic=" << image_topic_ << " yolo_use_cuda=" << yolo_use_cuda_
           << " focal_length=" << focal_length_ << " camera_pitch_deg=" << camera_pitch_deg_
           << " ego_frame_margin=" << ego_frame_margin_
           << " ego_max_shift_px=" << ego_max_shift_px_ << " odom_topic=" << odom_topic_
           << " kf3d_enable=" << kf3d_enable_ << " kf3d_accel_std=" << kf3d_params_.accel_std
           << " kf3d_range_rel_std=" << kf3d_params_.range_rel_std
           << " kf3d_target_width=" << kf3d_params_.target_width << " kf3d_min_box_px=" << kf3d_params_.min_box_px
           << " kf3d_min_updates=" << kf3d_min_updates_ << " kf3d_select_ema=" << kf3d_select_ema_
           << " verifier_enable=" << verifier_enable_ << " verifier_thresh=" << verifier_thresh_
           << " verifier_min_px=" << verifier_min_px_ << " refiner_enable=" << refiner_enable_
           << " | logs: " << log_dir_;
    log_event(params.str());

    // 卡尔曼：匀速模型，dt 每帧写入 transitionMatrix / processNoiseCov
    kf_.measurementMatrix = cv::Mat::zeros(4, 8, CV_32F);
    for (int i = 0; i < 4; ++i) kf_.measurementMatrix.at<float>(i, i) = 1.0f;

    initTensorRT();
    if (!detector_ready()) {
        log_event("ERROR: detector (" + detector_backend_ + ") failed to load, target can never be tracked");
    }

    // Faqat eng yangi kadr: 10 chuqurlikdagi navbat 60 fps kamera / ~51 fps detektorda to'lib, detektor
    // doim ~10 kadr (~180 ms) eski tasvirni ko'rardi. Shu kechikish yaqin masofada guidance LOS ini
    // 4-6 deg ortda qoldirib, dron nishon ustidan o'tib ketardi (run 20261101_093210, 1.17 m MISS).
    // dt kadr vaqt belgisidan olinadi, shuning uchun tashlab yuborilgan kadrlar Kalman ga ta'sir qilmaydi.
    uav_image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        image_topic_,
        rclcpp::QoS(rclcpp::KeepLast(1)).best_effort(),
        std::bind(&UavTopicSubscrib::image_callback, this, std::placeholders::_1)
    );

    if (ego_comp_) {
        odom_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions opts;
        opts.callback_group = odom_group_;
        odom_sub_ = this->create_subscription<px4_msgs::msg::VehicleOdometry>(
            odom_topic_, rclcpp::SensorDataQoS(),
            [this](const px4_msgs::msg::VehicleOdometry::SharedPtr m) {
                // PX4 q = [w, x, y, z]，FRD 机体 → NED
                const double w = m->q[0], x = m->q[1], y = m->q[2], z = m->q[3];
                const cv::Matx33d R(1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
                                    2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                                    2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y));
                const double t = this->now().seconds();
                const cv::Vec3d p(m->position[0], m->position[1], m->position[2]);
                const cv::Vec3d v(m->velocity[0], m->velocity[1], m->velocity[2]);
                std::lock_guard<std::mutex> lock(att_mutex_);
                att_hist_.push_back({t, R, cv::Vec4d(w, x, y, z), p, v});
                while (!att_hist_.empty() && t - att_hist_.front().t > 1.0) att_hist_.pop_front();
            },
            opts);
    }

    RCLCPP_INFO(this->get_logger(), "------------uav_topic_subscrib------------");

    uav_detect_result_publisher_ = this->create_publisher<RectMsg>("/camera_detect_result", 10);
    target_state_publisher_ =
        this->create_publisher<uav_common_msg::msg::TargetStateMsg>("/target_state", rclcpp::QoS(10));
    if (headless_) {
        annotated_image_publisher_ = this->create_publisher<sensor_msgs::msg::Image>("/camera_detect_image", 10);
    }
    uav_detect_result_thread_ = std::thread(&UavTopicSubscrib::uav_detect_result_loop, this);
}

void UavTopicSubscrib::log_event(const std::string& text)
{
    std::lock_guard<std::mutex> lock(log_mutex_);
    const double t = (this->now() - start_time_).seconds();
    std::ostringstream line;
    line << "[" << wall_clock() << "] [T+" << std::fixed << std::setprecision(3)
         << std::setw(8) << t << "s] " << text;
    if (events_log_.is_open()) {
        events_log_ << line.str() << std::endl;
    }
    RCLCPP_INFO(this->get_logger(), "%s", text.c_str());
}

const char* UavTopicSubscrib::state_name(TrackState s)
{
    switch (s) {
    case TrackState::NONE:     return "NONE";
    case TrackState::CANDIDATE: return "CANDIDATE";
    case TrackState::TRACKING: return "TRACKING";
    case TrackState::LOST:     return "LOST";
    case TrackState::SEARCH:   return "SEARCH";
    }
    return "?";
}

void UavTopicSubscrib::set_state(TrackState s, const std::string& reason)
{
    if (s == state_) return;

    std::ostringstream os;
    os << state_name(state_) << " -> " << state_name(s) << " | " << reason;
    if (state_ != TrackState::NONE && s == TrackState::NONE) {
        os << " | track lived " << std::fixed << std::setprecision(2)
           << (this->now() - track_start_).seconds() << "s";
    }
    if (state_ == TrackState::NONE) {
        track_start_ = this->now();
    }
    state_ = s;
    log_event(os.str());
}

// TRACKING → LOCKED，LOST → LOST（预测框），NONE / SEARCH → SEARCHING（无框）
uint8_t UavTopicSubscrib::published_status() const
{
    switch (state_) {
    case TrackState::TRACKING: return RectMsg::STATUS_LOCKED;
    case TrackState::LOST:     return RectMsg::STATUS_LOST;
    case TrackState::CANDIDATE: return RectMsg::STATUS_CANDIDATE;   // 确认中，不发布框
    default:                   return RectMsg::STATUS_SEARCHING;
    }
}

// 60 Hz 发布最新结果；相机帧超时则发布 -1（不再重复发送陈旧 bbox）
void UavTopicSubscrib::uav_detect_result_loop()
{
    rclcpp::WallRate loop_rate(60);
    bool was_stale = false;

    while (rclcpp::ok())
    {
        RectMsg out;
        bool stale, got_frame;
        {
            std::lock_guard<std::mutex> lock(result_mutex_);
            got_frame = got_frame_;
            stale = !got_frame_ || (this->now() - last_frame_rx_).seconds() > stale_timeout_s_;
            out.header.stamp = result_stamp_;
            out.x = result_rect_.x;
            out.y = result_rect_.y;
            out.width = result_rect_.width;
            out.height = result_rect_.height;
            out.status = result_status_;
            out.score = result_score_;
        }
        out.depth = 0;

        if (stale) {
            out.x = out.y = out.width = out.height = -1;
            out.status = RectMsg::STATUS_NO_CAMERA;
            out.score = 0.0f;
            out.header.stamp = this->now();
        }
        if (stale != was_stale && got_frame) {
            log_event(stale ? "WARNING: no camera frame for > stale_timeout_s, publishing 'no target'"
                            : "camera frames resumed");
        }
        was_stale = stale;

        uav_detect_result_publisher_->publish(out);

        loop_rate.sleep();
    }
}

// State of TargetKF3D at the capture time of this frame (predicted to t_img above, or just updated).
// Without own pose the filter was not predicted to t_img: published as invalid
void UavTopicSubscrib::publish_target_state(double t_img, bool own_ok, bool updated, const cv::Vec3d& p_own)
{
    uav_common_msg::msg::TargetStateMsg m;
    m.header.stamp = rclcpp::Time(int64_t(t_img * 1e9), this->get_clock()->get_clock_type());
    m.header.frame_id = "px4_local_ned";
    const bool singer = kf3d_singer_enable_ && kf3d_s_.ok();
    TargetKF3D& kf = singer ? kf3d_s_ : kf3d_;
    if (singer && own_ok) kf.predict(t_img);   // the tracking filter was predicted above; this one only on updates
    m.valid = own_ok && kf.ok();
    m.updated = m.valid && updated;
    if (m.valid) {
        const cv::Vec3d p = kf.pos(), v = kf.vel(), a = kf.acc();
        const auto& P = kf.cov();
        for (int i = 0; i < 3; ++i) {
            m.position_ned[i] = p[i];
            m.velocity_ned[i] = v[i];
            m.acceleration_ned[i] = a[i];
        }
        m.has_acceleration = singer;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) m.covariance[6 * i + j] = P(i, j);
        m.updates = uint32_t(kf.updates());
        m.time_since_update_s = kf3d_t_upd_ >= 0.0 ? float(t_img - kf3d_t_upd_) : -1.0f;
        m.range_m = float(cv::norm(p - p_own));
    }
    target_state_publisher_->publish(m);
}

double UavTopicSubscrib::iou(const cv::Rect& a, const cv::Rect& b)
{
    const double inter = (a & b).area();
    const double uni = a.area() + b.area() - inter;
    return uni > 0 ? inter / uni : 0.0;
}

double UavTopicSubscrib::center_dist(const cv::Rect& a, const cv::Rect& b)
{
    const cv::Point2d ca(a.x + a.width / 2.0, a.y + a.height / 2.0);
    const cv::Point2d cb(b.x + b.width / 2.0, b.y + b.height / 2.0);
    return cv::norm(ca - cb);
}

// Backend detection on one detector input image (box in that image's px, classId = model class)
std::vector<Detection> UavTopicSubscrib::run_detector(const cv::Mat& img) const
{
    if (aerial_detector_) {
        std::vector<Detection> out;
        for (const auto& a : aerial_detector_->detect(img)) {
            const int x = int(std::lround(a.x1)), y = int(std::lround(a.y1));
            const cv::Rect box(x, y, std::max(1, int(std::lround(a.x2)) - x), std::max(1, int(std::lround(a.y2)) - y));
            out.push_back({box, a.confidence, a.class_id, a.drone_pct, a.top_other_class, a.top_other_pct,
                           int(a.verdict)});
        }
        return out;
    }
    return yolo_detector_ ? yolo_detector_->detect(img) : std::vector<Detection>{};
}

bool UavTopicSubscrib::is_target_class(int cls) const
{
    // the 1-class YOLO always reports class 0
    if (!aerial_detector_) return true;
    return std::find(aerial_target_classes_.begin(), aerial_target_classes_.end(), int64_t(cls)) !=
           aerial_target_classes_.end();
}

// 在 area 内运行 YOLO，结果换回整幅图坐标并裁到图像内
// scale: frame px -> YOLO input px wanted (< 1 shrinks a close target, see roi_max_target_px)
std::vector<Detection> UavTopicSubscrib::detect_in(const cv::Mat& frame, const cv::Rect& area, double scale) const
{
    const cv::Rect bounds(0, 0, frame.cols, frame.rows);
    cv::Mat img = frame(area);
    // the letterbox already shrinks an area larger than the input; resize only for the rest
    const double letterbox = std::min(1.0, double(kYoloInputPx) / std::max(area.width, area.height));
    // total frame -> input scale; below the letterbox scale the area is shrunk and padded
    const double sc = std::min(scale, letterbox);
    cv::Point off(0, 0);
    if (sc < letterbox * 0.999) {
        // YoloDetector::letterbox scales any image to the 640 input, up as well: a shrunk ROI was
        // scaled back up (detail lost, nothing gained) and a 150 px target reached YOLO at 89 px,
        // where it is found in 2% of the frames (learning/eval_close_range.py). Pad it instead.
        cv::Mat small;
        cv::resize(img, small, cv::Size(), sc, sc, cv::INTER_AREA);
        cv::Mat canvas(kYoloInputPx, kYoloInputPx, CV_8UC3, cv::Scalar(114, 114, 114));
        off = cv::Point((kYoloInputPx - small.cols) / 2, (kYoloInputPx - small.rows) / 2);
        small.copyTo(canvas(cv::Rect(off, small.size())));
        img = canvas;
    }
    std::vector<Detection> dets = run_detector(img);
    std::vector<Detection> out;
    for (auto& det : dets) {
        if (sc < letterbox * 0.999) {
            det.box = cv::Rect(int(std::lround((det.box.x - off.x) / sc)), int(std::lround((det.box.y - off.y) / sc)),
                               int(std::lround(det.box.width / sc)), int(std::lround(det.box.height / sc)));
        }
        det.box = (det.box + area.tl()) & bounds;
        if (det.box.area() > 0) out.push_back(det);
    }
    return out;
}

// 原分辨率分块（SAHI）：全图缩放到 640 时 1920x1080 缩小 3 倍，远处小目标只剩几个像素
void UavTopicSubscrib::build_search_tiles(int cols, int rows)
{
    const int side = std::min({search_tile_px_, cols, rows});
    const int step = std::max(1, int(side * (1.0 - search_tile_overlap_)));
    std::vector<int> xs, ys;
    for (int x = 0; ; x += step) { xs.push_back(std::min(x, cols - side)); if (x + side >= cols) break; }
    for (int y = 0; ; y += step) { ys.push_back(std::min(y, rows - side)); if (y + side >= rows) break; }
    search_tiles_.clear();
    for (int y : ys)
        for (int x : xs)
            search_tiles_.emplace_back(x, y, side, side);
    // whole frame (letterboxed to 640): a close target is too large for the native tiles
    if (search_full_frame_) search_tiles_.emplace_back(0, 0, cols, rows);

    std::ostringstream os;
    os << "search grid: " << xs.size() << "x" << ys.size() << " tiles of " << side << " px"
       << (search_full_frame_ ? " + whole frame" : "") << ", "
       << search_tiles_per_frame_ << " per frame (mode=" << search_mode_ << ")";
    log_event(os.str());
}

// NONE / SEARCH：整幅图搜索。tiles 模式每帧轮转处理 search_tiles_per_frame 块
std::vector<Detection> UavTopicSubscrib::detect_search(const cv::Mat& frame, std::vector<cv::Rect>& areas)
{
    if (search_mode_ != "tiles") {
        areas.emplace_back(0, 0, frame.cols, frame.rows);
        return detect_in(frame, areas.back());
    }
    std::vector<Detection> dets;
    const int n = std::min<int>(search_tiles_per_frame_, search_tiles_.size());
    for (int i = 0; i < n; ++i) {
        areas.push_back(search_tiles_[search_tile_++ % search_tiles_.size()]);
        auto d = detect_in(frame, areas.back());
        dets.insert(dets.end(), d.begin(), d.end());
    }
    // every frame: the whole frame shrunk by search_downscale (see the header)
    if (search_downscale_ > 0.0) {
        areas.emplace_back(0, 0, frame.cols, frame.rows);
        auto d = detect_in(frame, areas.back(), search_downscale_);
        dets.insert(dets.end(), d.begin(), d.end());
    }
    return dets;
}

// 搜索区域边长 = max(w, h) * (roi_base + roi_per_miss * missed)，不小于 roi_min_px
double UavTopicSubscrib::roi_side() const
{
    const cv::Size2d sz = kf_size();
    const double w = sz.width, h = sz.height;
    return std::max(double(roi_min_px_), std::max(w, h) * (roi_base_ + roi_per_miss_ * missed_));
}

// Matching radius around the prediction: from the target size, not from the (640 px) YOLO ROI
double UavTopicSubscrib::gate_radius() const
{
    const cv::Size2d sz = kf_size();
    const double w = sz.width, h = sz.height;
    const double side = std::clamp(std::max(w, h) * (roi_base_ + roi_per_miss_ * missed_),
                                   double(gate_min_px_), double(gate_max_px_));
    return gate_factor_ * side / 2.0;
}

// A detection must have about the predicted size: a 7 px blob is not the 21 px target
bool UavTopicSubscrib::size_ok(const cv::Rect& box, const cv::Rect& pred) const
{
    const double ds = std::max(box.width, box.height);
    const double ps = std::max(1, std::max(pred.width, pred.height));
    if (std::abs(ds - ps) <= match_size_tol_px_) return true;
    const double r = ds / ps;
    return r <= match_max_size_ratio_ && r >= 1.0 / match_max_size_ratio_;
}

// frame px -> YOLO input px for the track ROI: the predicted target is at most roi_max_target_px
double UavTopicSubscrib::roi_scale() const
{
    const cv::Size2d sz = kf_size();
    const double s = std::max(sz.width, sz.height);
    if (roi_max_target_px_ <= 0 || s <= roi_max_target_px_) return 1.0;
    return roi_max_target_px_ / s;
}

// scale < 1: the ROI covers the input at that scale (more context, the frame edge permitting)
cv::Rect UavTopicSubscrib::track_roi(const cv::Rect& bounds, double scale, const cv::Point2d& centre) const
{
    const double want = std::max(roi_side(), kYoloInputPx / std::max(scale, 1e-3));
    const int side = int(std::min({want, double(bounds.width), double(bounds.height)}));
    const double cx = centre.x, cy = centre.y;
    const int x = std::clamp(int(cx - side / 2.0), 0, bounds.width - side);
    const int y = std::clamp(int(cy - side / 2.0), 0, bounds.height - side);
    return cv::Rect(x, y, side, side);
}

// 匀速模型：位置 += 速度 * dt；过程噪声为离散白噪声加速度
void UavTopicSubscrib::kf_set_dt(double dt)
{
    kf_.transitionMatrix = cv::Mat::eye(8, 8, CV_32F);
    kf_.processNoiseCov = cv::Mat::zeros(8, 8, CV_32F);
    // a close target accelerates faster in the image: scale the centre noise with its size
    double a_pos = kf_accel_pos_;
    if (state_ != TrackState::NONE && kf_accel_size_ > 0.0) {
        const cv::Size2d sz = kf_size();
        a_pos = std::max(a_pos, kf_accel_size_ * std::max(sz.width, sz.height));
    }
    for (int i = 0; i < 4; ++i) {
        kf_.transitionMatrix.at<float>(i, i + 4) = float(dt);
        // size states are 1/size: the relative acceleration kf_accel_logsize scales with 1/size
        const double a = i < 2 ? a_pos : kf_accel_logsize_ * kf_inv(kf_.statePost.at<float>(i));
        const double q = a * a;
        kf_.processNoiseCov.at<float>(i, i)         = float(q * dt * dt * dt * dt / 4.0);
        kf_.processNoiseCov.at<float>(i, i + 4)     = float(q * dt * dt * dt / 2.0);
        kf_.processNoiseCov.at<float>(i + 4, i)     = float(q * dt * dt * dt / 2.0);
        kf_.processNoiseCov.at<float>(i + 4, i + 4) = float(q * dt * dt);
    }
}

// 新航迹：位置/尺寸取检测框，速度 0，速度协方差取大值（未知）
void UavTopicSubscrib::kf_init(const cv::Rect& box)
{
    kf_.statePost = cv::Mat::zeros(8, 1, CV_32F);
    kf_.statePost.at<float>(0) = box.x + box.width / 2.0f;
    kf_.statePost.at<float>(1) = box.y + box.height / 2.0f;
    // Size states are 1/w, 1/h. Closing at a constant speed, the size grows hyperbolically and 1/size
    // falls linearly, which the constant-rate model follows exactly. The former ln(size) state grew
    // exponentially: the prediction trailed the true size by 0.55x at 3-5 m and 0.22x below 3 m
    // (runs 20261101_184300-185248), so a correct YOLO box failed size_ok and the ROI shrank.
    kf_.statePost.at<float>(2) = 1.0f / float(std::max(1, box.width));
    kf_.statePost.at<float>(3) = 1.0f / float(std::max(1, box.height));
    kf_.errorCovPost = cv::Mat::zeros(8, 8, CV_32F);
    // relative size std: kf_init_pos_std px on the box size
    const double size = std::max(1, std::max(box.width, box.height));
    const double rel_std = std::min(1.0, kf_init_pos_std_ / size);
    for (int i = 0; i < 4; ++i) {
        const double u = kf_.statePost.at<float>(i);
        const double p = i < 2 ? kf_init_pos_std_ : rel_std * u;
        const double v = i < 2 ? kf_init_vel_std_ : kf_init_lograte_std_ * u;
        kf_.errorCovPost.at<float>(i, i)         = float(p * p);
        kf_.errorCovPost.at<float>(i + 4, i + 4) = float(v * v);
    }
}

// 观测噪声随目标尺寸和置信度调整：小目标 / 低置信度 → 噪声大，更信任预测。尺寸观测噪声取位置的 2 倍
void UavTopicSubscrib::kf_correct(const Detection& det)
{
    const double size = std::max(det.box.width, det.box.height);
    const double sigma = kf_meas_px_ * std::max(1.0, kf_meas_small_px_ / std::max(size, 1.0)) /
                         std::max(double(det.conf), 0.05);
    kf_.measurementNoiseCov = cv::Mat::zeros(4, 4, CV_32F);
    kf_.measurementNoiseCov.at<float>(0, 0) = float(sigma * sigma);
    kf_.measurementNoiseCov.at<float>(1, 1) = float(sigma * sigma);
    // size std 2 sigma px -> std of 1/size: 2 sigma / size^2 (per axis)
    const double w = std::max(1, det.box.width), h = std::max(1, det.box.height);
    const double sw = 2.0 * sigma / (w * w);
    const double sh = 2.0 * sigma / (h * h);
    kf_.measurementNoiseCov.at<float>(2, 2) = float(sw * sw);
    kf_.measurementNoiseCov.at<float>(3, 3) = float(sh * sh);

    cv::Mat z = (cv::Mat_<float>(4, 1) << det.box.x + det.box.width / 2.0f, det.box.y + det.box.height / 2.0f,
                 float(1.0 / w), float(1.0 / h));
    kf_.correct(z);
}

// 1/size state clamped to sizes [2, 4096] px: a diverged rate (or a prediction past contact,
// where 1/size crosses 0) cannot overflow
double UavTopicSubscrib::kf_inv(double u)
{
    return std::clamp(u, 1.0 / 4096.0, 0.5);
}

cv::Size2d UavTopicSubscrib::kf_size() const
{
    return {1.0 / kf_inv(kf_.statePost.at<float>(2)), 1.0 / kf_inv(kf_.statePost.at<float>(3))};
}

// d(ln size)/dt = -(d(1/size)/dt) / (1/size), larger of the two axes, 1/s
double UavTopicSubscrib::kf_lograte() const
{
    double r = -1e9;
    for (int i = 2; i < 4; ++i) r = std::max(r, -kf_.statePost.at<float>(i + 4) / kf_inv(kf_.statePost.at<float>(i)));
    return r;
}

cv::Rect UavTopicSubscrib::kf_rect(const cv::Mat& s) const
{
    const float w = float(1.0 / kf_inv(s.at<float>(2)));
    const float h = float(1.0 / kf_inv(s.at<float>(3)));
    return cv::Rect(int(std::lround(s.at<float>(0) - w / 2)), int(std::lround(s.at<float>(1) - h / 2)),
                    int(std::lround(w)), int(std::lround(h)));
}

// 图像时刻的机体姿态：取接收时刻最近的样本（odometry ~100 Hz，误差 < 5 ms）
bool UavTopicSubscrib::att_at(double t, cv::Matx33d& R)
{
    std::lock_guard<std::mutex> lock(att_mutex_);
    if (att_hist_.empty()) return false;
    const AttSample* best = &att_hist_.front();
    for (const auto& s : att_hist_) {
        if (std::abs(s.t - t) < std::abs(best->t - t)) best = &s;
    }
    if (std::abs(best->t - t) > 0.1) return false;   // 姿态过旧（odometry 中断）
    R = best->R_b2n;
    return true;
}

bool UavTopicSubscrib::pose_at(double t, AttSample& out)
{
    std::lock_guard<std::mutex> lock(att_mutex_);
    if (att_hist_.empty()) return false;
    const AttSample* best = &att_hist_.front();
    for (const auto& s : att_hist_) {
        if (std::abs(s.t - t) < std::abs(best->t - t)) best = &s;
    }
    if (std::abs(best->t - t) > 0.1) return false;
    out = *best;
    out.p += best->v * (t - best->t);
    out.t = t;
    return true;
}

// 像点 (u, v) 在两帧之间仅因自身旋转产生的位移（纯旋转单应，忽略平移：目标远大于帧间位移）
cv::Point2d UavTopicSubscrib::ego_shift(const cv::Matx33d& R0, const cv::Matx33d& R1, double u, double v,
                                        int cols, int rows) const
{
    // 相机系 → 机体系：Cx → By，Cy → Bz，Cz → Bx（与 uav_vision_png 的 R_c2b 一致）
    const double pitch = camera_pitch_deg_ * M_PI / 180.0;   // 上仰安装角
    const cv::Matx33d R_c2b(0, std::sin(pitch),  std::cos(pitch),
                            1, 0,                0,
                            0, std::cos(pitch), -std::sin(pitch));
    const double cx = cols / 2.0, cy = rows / 2.0;
    const cv::Vec3d d0((u - cx) / focal_length_, (v - cy) / focal_length_, 1.0);
    const cv::Vec3d d1 = R_c2b.t() * R1.t() * R0 * R_c2b * d0;
    if (d1[2] < 0.1) return {0.0, 0.0};   // 转到相机背后：不补偿
    return {focal_length_ * d1[0] / d1[2] + cx - u, focal_length_ * d1[1] / d1[2] + cy - v};
}

void UavTopicSubscrib::image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
{
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        last_frame_rx_ = this->now();
        got_frame_ = true;
    }
    frame_id_++;
    verifier_checked_ = 0;
    verifier_logit_ = 0.0f;
    verifier_box_ = cv::Rect(-1, -1, -1, -1);

    // 5. 图像转换
    cv_bridge::CvImagePtr cv_ptr;
    try
    {
        cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    }
    catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        return;
    }
    cv::Mat& frame = cv_ptr->image;
    const cv::Rect bounds(0, 0, frame.cols, frame.rows);
    if (search_tiles_.empty()) build_search_tiles(frame.cols, frame.rows);

    const int64 t_start = cv::getTickCount();

    // 6-7. dt 取图像时间戳差（首帧按 30 Hz），写入卡尔曼转移矩阵
    const double stamp = rclcpp::Time(msg->header.stamp).seconds();
    double dt = prev_stamp_s_ < 0 ? 1.0 / 30.0 : stamp - prev_stamp_s_;
    dt = std::clamp(dt, 1e-3, max_dt_s_);
    prev_stamp_s_ = stamp;
    frame_stamp_s_ = stamp;
    frame_dt_s_ = dt;
    kf_set_dt(dt);

    // 自身旋转补偿：先把上一帧的航迹中心转到本帧相机系，卡尔曼速度只承担目标自身的运动
    cv::Point2d ego(0.0, 0.0);
    EgoSkip ego_skip = EgoSkip::NONE;
    // stamp = arrival time; the attitude belongs to the capture time (image_latency_s earlier)
    const double now_s = this->now().seconds();
    const double t_img = (std::abs(now_s - stamp) < 0.5 ? stamp : now_s) - image_latency_s_;
    AttSample own{};
    const bool own_ok = pose_at(t_img, own);
    if (ego_comp_) {
        cv::Matx33d R1;
        if (att_at(t_img, R1)) {
            if (state_ != TrackState::NONE && prev_R_ok_) {
                const double u = kf_.statePost.at<float>(0), v = kf_.statePost.at<float>(1);
                const double mx = ego_frame_margin_ * frame.cols, my = ego_frame_margin_ * frame.rows;
                if (u < -mx || u > frame.cols + mx || v < -my || v > frame.rows + my) {
                    ego_skip = EgoSkip::OFF_FRAME;
                } else {
                    const cv::Point2d s = ego_shift(prev_R_b2n_, R1, u, v, frame.cols, frame.rows);
                    if (std::hypot(s.x, s.y) > ego_max_shift_px_) {
                        ego_skip = EgoSkip::TOO_LARGE;
                    } else {
                        ego = s;
                        kf_.statePost.at<float>(0) += float(ego.x);
                        kf_.statePost.at<float>(1) += float(ego.y);
                    }
                }
            }
            prev_R_b2n_ = R1;
            prev_R_ok_ = true;
        } else {
            prev_R_ok_ = false;
        }
    }

    // 卡尔曼速度限幅（中心 vx, vy）
    auto clamp_kf_vel = [this]() {
        const cv::Size2d sz = kf_size();
        const double size = std::max(sz.width, sz.height);
        const float lim = float(std::max(kf_max_vel_px_, kf_max_vel_size_ * size));
        for (int i = 4; i < 6; ++i) {
            float& v = kf_.statePost.at<float>(i);
            v = std::clamp(v, -lim, lim);
        }
        // |d(ln size)/dt| <= kf_max_lograte, i.e. |d(1/size)/dt| <= kf_max_lograte / size
        for (int i = 6; i < 8; ++i) {
            float& u = kf_.statePost.at<float>(i - 4);
            u = float(kf_inv(u));
            const float rlim = float(kf_max_lograte_ * u);
            float& v = kf_.statePost.at<float>(i);
            v = std::clamp(v, -rlim, rlim);
        }
    };

    // 14. 有航迹时先预测：搜索区域和匹配都以本帧预测为中心（OpenCV predict 同时写入 statePost）
    if (state_ != TrackState::NONE) {
        kf_.predict();
    }
    const cv::Rect pred2 = kf_rect(kf_.statePost);
    cv::Rect pred = pred2;

    // 3D prediction: TargetKF3D at the capture time, projected through the own pose. Used instead of the
    // 2D one when its recent distance to the matched measurements (EMA) is the smaller of the two
    if (kf3d_enable_ && !kf3d_cam_ok_) {
        kf3d_ = TargetKF3D(kf3d_params_, TargetKF3D::Camera::make(focal_length_, frame.cols, frame.rows,
                                                                  camera_pitch_deg_));
        kf3d_s_ = TargetKF3D(kf3d_s_params_, kf3d_.camera());
        kf3d_cam_ok_ = true;
    }
    if (state_ == TrackState::NONE) kf3d_reset();
    cv::Point2d pred3(-1.0, -1.0), pred3_raw(-1.0, -1.0);
    double kf3d_range = -1.0;
    bool have3 = false, use3 = false;
    const double pred_size = std::max({pred2.width, pred2.height, 1});
    refine_res_ = {0.0, 0.0};
    if (kf3d_enable_ && own_ok && kf3d_.ok()) {
        kf3d_.predict(t_img);
        cv::Point2d uv;
        const double mx = ego_frame_margin_ * frame.cols, my = ego_frame_margin_ * frame.rows;
        if (kf3d_.updates() >= kf3d_min_updates_ && kf3d_.project(own.p, own.R_b2n, uv, kf3d_range) &&
            uv.x > -mx && uv.x < frame.cols + mx && uv.y > -my && uv.y < frame.rows + my) {
            pred3_raw = uv;
            pred3 = uv;
            if (refiner_ && (state_ == TrackState::TRACKING || state_ == TrackState::LOST)) {
                const auto f = MotionRefiner::features(
                    pred_size, kf3d_range, kf3d_.vel(), own.v, own.R_b2n, t_prev_own_ >= 0.0 ? &R_prev_own_ : nullptr,
                    t_prev_own_ >= 0.0 ? t_img - t_prev_own_ : 0.0, kf3d_t_upd_ >= 0.0 ? t_img - kf3d_t_upd_ : 1.0,
                    innov_hist_, t_img, kf3d_.camera().R_c2b);
                refine_res_ = refiner_->residual(f);
                pred3 += refine_res_ * pred_size;
            }
            have3 = true;
            use3 = ema3_ >= 0.0 && ema2_ >= 0.0 && ema3_ < ema2_ &&
                   (state_ == TrackState::TRACKING || state_ == TrackState::LOST);
        }
    }
    if (use3) {
        pred = cv::Rect(int(std::lround(pred3.x - pred2.width / 2.0)), int(std::lround(pred3.y - pred2.height / 2.0)),
                        pred2.width, pred2.height);
    }

    // 8-11. 选搜索区域并检测；检测器内部已按 0.4 过滤，这里再按 det_conf_thresh 过滤
    double yolo_ms = 0.0;
    std::vector<cv::Rect> areas;
    cv::Rect roi(-1, -1, -1, -1);
    std::vector<Detection> dets;
    if (detector_ready()) {
        const int64 t = cv::getTickCount();
        if (state_ == TrackState::NONE || state_ == TrackState::SEARCH) {
            dets = detect_search(frame, areas);
        } else {
            const double scale = roi_scale();
            roi = track_roi(bounds, scale, cv::Point2d(pred.x + pred.width / 2.0, pred.y + pred.height / 2.0));
            areas.push_back(roi);
            dets = detect_in(frame, roi, scale);
        }
        yolo_ms = ms_since(t);
    }
    // Non-target classes (bird / helicopter / airplane with the aerial model) never reach the tracker;
    // counted and logged (n_other / other_cls / other_conf) to measure the class confusion
    frame_dets_ = dets;   // log / overlay copy, before any filter
    n_other_ = 0;
    other_cls_ = -1;
    other_conf_ = 0.0f;
    dets.erase(std::remove_if(dets.begin(), dets.end(), [&](const Detection& d) {
                   if (is_target_class(d.classId)) return false;
                   ++n_other_;
                   if (d.classId >= 0 && d.classId < int(other_class_counts_.size())) ++other_class_counts_[d.classId];
                   if (d.conf > other_conf_) { other_conf_ = d.conf; other_cls_ = d.classId; }
                   return true;
               }),
               dets.end());
    // 有航迹（TRACKING / LOST）时只在预测门限内匹配，允许更低的置信度
    // SEARCH：预测已陈旧，重新捕获等同新建航迹，需要 det_init_thresh（run 20261031_182649：
    // 漏检 84 帧后以 0.81 捕获 141 m 外的 7 px 地面误检，无人机追了过去）
    // CANDIDATE：确认中，匹配需 det_conf_thresh，计入确认需 det_init_thresh
    const bool tracking = state_ == TrackState::TRACKING || state_ == TrackState::LOST;
    const double conf_thresh = tracking ? det_track_thresh_
                             : state_ == TrackState::SEARCH ? det_init_thresh_ : det_conf_thresh_;
    dets.erase(std::remove_if(dets.begin(), dets.end(),
                              [&](const Detection& d) { return d.conf < conf_thresh; }),
               dets.end());
    // Starting a track (NONE / SEARCH / CANDIDATE): a box as large as the 640 px detector tile in both
    // directions is a tile artifact, not a target (webcam run 20261203_092731: ~636x636 boxes on an
    // empty scene, 81 in 60 s). det_max_box_frac (0 = off) additionally limits the frame fraction. A
    // plain fraction limit alone rejected the real close-up drone in DroneTest2 (509 px box), so it is
    // off by default. Tracking keeps big boxes: a close target is legitimately large.
    if (!tracking && (det_tile_artifact_px_ > 0 || det_max_box_frac_ > 0.0)) {
        dets.erase(std::remove_if(dets.begin(), dets.end(), [&](const Detection& d) {
                       const bool big =
                           (det_tile_artifact_px_ > 0 && d.box.width >= det_tile_artifact_px_ &&
                            d.box.height >= det_tile_artifact_px_) ||
                           (det_max_box_frac_ > 0.0 && (d.box.width > det_max_box_frac_ * frame.cols ||
                                                        d.box.height > det_max_box_frac_ * frame.rows));
                       if (big) ++n_big_rejected_;
                       return big;
                   }),
                   dets.end());
    }

    // 12. 选匹配检测
    const Detection* best = nullptr;
    double innov = -1.0;
    // SEARCH: the prediction has coasted 20+ frames (often off-screen after the target left the FOV),
    // so gating on it threw away every re-detection: 686 visible frames in SEARCH, 0 re-acquired, each
    // track waited search_max_misses frames for NONE (run 20261101_200247, 50 km/h orbit). Pick like
    // NONE; CANDIDATE confirmation (reacq_confirm_hits + verifier) still guards against ground FPs
    if (state_ == TrackState::NONE || state_ == TrackState::SEARCH) {
        for (const auto& d : dets) {
            if (d.conf >= det_init_thresh_ && (!best || d.conf > best->conf)) best = &d;
        }
    } else {
        // 预测框有重叠时取 IoU 最大，否则取中心最近；超出门限视为无检测
        const double gate = gate_radius();
        double best_iou = 0.0, best_dist = 0.0;
        for (const auto& d : dets) {
            const double dist = center_dist(d.box, pred);
            if (dist > gate || !size_ok(d.box, pred)) continue;
            const double ov = iou(d.box, pred);
            const bool better = !best || (ov > best_iou) || (ov == best_iou && dist < best_dist);
            if (better) {
                best = &d;
                best_iou = ov;
                best_dist = dist;
            }
        }
        if (best) innov = best_dist;

        // Recovery: nothing in the gate, but a confident, size-consistent YOLO box just outside it.
        // A 220 deg/s roll moved the target 77 px in one frame; the prediction kept going the other
        // way, YOLO found the target every frame 90+ px from it and LightTrack latched onto the
        // background next to the prediction (score 0.96) until the track was lost at 8.6 m
        // (run 20261101_084355). A YOLO box beats a LightTrack box.
        if (!best && tracking && recover_gate_factor_ > 1.0) {
            const double rgate = gate * recover_gate_factor_;
            for (const auto& d : dets) {
                if (d.conf < recover_conf_) continue;
                const double dist = center_dist(d.box, pred);
                if (dist > rgate || !size_ok(d.box, pred)) continue;
                if (!best || d.conf > best->conf) { best = &d; best_dist = dist; }
            }
            if (best) {
                std::ostringstream os;
                os << "YOLO recovery outside the gate: score=" << std::fixed << std::setprecision(2) << best->conf
                   << " innov=" << std::setprecision(0) << best_dist << "px (gate " << gate << "px)";
                // A ground sign scored 0.87 after a 1 m pass and was taken here (run 20261101_115528)
                if (verify(frame, best->box)) {
                    innov = best_dist;
                } else {
                    os << " -> rejected by the verifier (logit " << std::setprecision(2) << verifier_logit_ << ")";
                    best = nullptr;
                }
                log_event(os.str());
            }
        }
    }

    // YOLO 匹配：刷新 LightTrack 模板（目标逼近时尺寸/外观持续变化）。
    // YOLO 漏检且有航迹：LightTrack 桥接，最多 sot_max_frames 帧
    int src = best ? 1 : 0;
    sot_score_ = 0.0f;
    Detection sot_det{};
    if (best) {
        sot_streak_ = 0;
        if (sot_ && best->conf >= sot_template_thresh_) sot_init(frame, best->box);
    } else if (tracking && sot_ready_) {
        const double sot_gate = std::max(40.0, 1.5 * std::max(pred.width, pred.height));
        bool sot_ok = sot_streak_ < sot_max_frames_ && sot_track(frame, pred, sot_gate, sot_det);
        // LightTrack's score stays 0.95+ on the background beside a close target: check the content
        if (sot_ok && !verify(frame, sot_det.box)) {
            sot_ok = false;
            sot_verifier_rejects_++;
        }
        if (sot_ok) {
            best = &sot_det;
            innov = center_dist(sot_det.box, pred);
            src = 2;
            sot_streak_++;
            sot_fail_ = 0;
        } else if (sot_streak_ >= sot_max_frames_) {
            log_event("LightTrack bridge limit reached (" + std::to_string(sot_streak_) +
                      " frames without YOLO), template dropped");
            sot_ready_ = false;
            sot_streak_ = 0;
        } else if (++sot_fail_ > (std::max({sot_ref_size_.width, sot_ref_size_.height, pred.width, pred.height})
                                      >= sot_retry_min_px_ ? sot_retry_frames_ : 0)) {
            // A single rejection (blur, a fast scale step) no longer drops the template: LightTrack
            // restarts from the Kalman prediction next frame
            log_event("LightTrack rejected " + std::to_string(sot_fail_) + " frames in a row, template dropped" +
                      (verifier_checked_ == 2 ? " (last by the verifier)" : ""));
            sot_ready_ = false;
            sot_streak_ = 0;
            sot_fail_ = 0;
        }
    }
    if (state_ == TrackState::NONE || state_ == TrackState::SEARCH) sot_streak_ = 0;

    // 3D filter: selector EMAs (distance of each prediction to this measurement), then the update.
    // A detection in NONE / SEARCH starts a new candidate track: the 3D track restarts with it
    bool kf3d_updated = false;
    if (kf3d_enable_ && best) {
        const cv::Point2d m(best->box.x + best->box.width / 2.0, best->box.y + best->box.height / 2.0);
        if (state_ == TrackState::NONE || state_ == TrackState::SEARCH) {
            kf3d_reset();
        } else if (state_ == TrackState::TRACKING || state_ == TrackState::LOST) {
            const double d2 = cv::norm(cv::Point2d(pred2.x + pred2.width / 2.0, pred2.y + pred2.height / 2.0) - m);
            ema2_ = ema2_ < 0.0 ? d2 : ema2_ + kf3d_select_ema_ * (d2 - ema2_);
            if (have3) {
                const double d3 = cv::norm(pred3 - m);
                ema3_ = ema3_ < 0.0 ? d3 : ema3_ + kf3d_select_ema_ * (d3 - ema3_);
            }
        }
        if (own_ok) {
            const double size = std::max(best->box.width, best->box.height);
            const double conf = src == 2 ? sot_conf_ : double(best->conf);
            const double sigma = kf_meas_px_ * std::max(1.0, kf_meas_small_px_ / std::max(size, 1.0)) /
                                 std::max(conf, 0.05);
            if (have3) {
                // refiner input: innovation of the raw (unrefined) 3D prediction
                innov_hist_.push_front({(m.x - pred3_raw.x) / pred_size, (m.y - pred3_raw.y) / pred_size, t_img});
                while (int(innov_hist_.size()) > MotionRefiner::kHist) innov_hist_.pop_back();
            }
            const auto res = kf3d_.update(t_img, m.x, m.y, best->box.width, sigma, own.p, own.R_b2n);
            if (kf3d_singer_enable_) {
                // restarts follow the tracking filter: both describe the same track
                if (res == TargetKF3D::Update::RESTART || res == TargetKF3D::Update::INIT) kf3d_s_.reset();
                kf3d_s_.update(t_img, m.x, m.y, best->box.width, sigma, own.p, own.R_b2n);
            }
            if (res == TargetKF3D::Update::RESTART) {
                // the 3D track restarts: its prediction is not trusted until it re-earns the selector
                ema3_ = -1.0;
                innov_hist_.clear();
                log_event("3D filter restarted: measurements inconsistent with its track");
            } else if (res == TargetKF3D::Update::INIT) {
                innov_hist_.clear();
            }
            if (res != TargetKF3D::Update::TOO_SMALL) kf3d_t_upd_ = t_img;
            kf3d_updated = res == TargetKF3D::Update::UPDATE || res == TargetKF3D::Update::INIT ||
                           res == TargetKF3D::Update::RESTART;
        }
    }
    if (kf3d_enable_) publish_target_state(t_img, own_ok, kf3d_updated, own.p);

    // 13. 无航迹：用检测初始化候选航迹，下一帧开始预测；确认前不发布
    auto start_candidate = [&](const std::string& how) {
        cand_frames_ = 1;
        cand_hits_ = best->conf >= det_init_thresh_ && verify(frame, best->box) ? 1.0 : 0.0;
        cand_misses_ = 0;
        cand_t0_s_ = cand_last_match_s_ = frame_stamp_s_;
        cand_matches_ = 0;
        missed_ = 0;
        std::ostringstream os;
        os << how << ": score=" << std::fixed << std::setprecision(2) << best->conf
           << " bbox=" << rect_str(best->box) << ", confirming";
        set_state(TrackState::CANDIDATE, os.str());
    };
    if (state_ == TrackState::NONE) {
        if (best) {
            kf_init(best->box);
            start_candidate("candidate");
        }
    } else if (state_ == TrackState::CANDIDATE) {
        cand_frames_++;
        if (best) {
            kf_correct(*best);
            clamp_kf_vel();
            cand_misses_ = 0;
            cand_last_match_s_ = frame_stamp_s_;
            cand_matches_++;
            // Weak matches (det_conf_thresh <= conf < det_init_thresh) are partial evidence: at 12-16 px the model scores a
            // real drone 0.3-0.5 on half of the frames, and counting only conf >= 0.5 dropped it (replay of
            // DroneTest1-6: 5 -> 17 confirmed candidates of 17 in DroneTest5). The verifier still has to agree.
            const bool strong = best->conf >= det_init_thresh_;
            if ((strong || reacq_weak_weight_ > 0.0) && verify(frame, best->box))
                cand_hits_ += strong ? 1.0 : reacq_weak_weight_;
        } else {
            cand_misses_++;
        }
        std::ostringstream os;
        if (cand_hits_ >= reacq_confirm_hits_) {
            os << "track confirmed: " << std::fixed << std::setprecision(1) << cand_hits_ << " hits in " << cand_frames_ << " frames / "
               << std::setprecision(2) << frame_stamp_s_ - cand_t0_s_ << " s";
            missed_ = 0;
            set_state(TrackState::TRACKING, os.str());
        } else if (reacq_window_s_ > 0.0
                       ? ((cand_misses_ > reacq_max_misses_ &&
                           frame_stamp_s_ - cand_last_match_s_ >
                               (cand_matches_ > 0 ? reacq_max_miss_s_ : std::min(reacq_first_miss_s_, reacq_max_miss_s_))) ||
                          frame_stamp_s_ - cand_t0_s_ >= reacq_window_s_)
                       : (cand_misses_ > reacq_max_misses_ || cand_frames_ >= reacq_window_)) {
            os << "candidate rejected: " << std::fixed << std::setprecision(1) << cand_hits_ << "/" << reacq_confirm_hits_
               << " hits (conf >= " << det_init_thresh_ << ", weak x" << reacq_weak_weight_ << ") in " << cand_frames_
               << " frames / " << std::setprecision(2) << frame_stamp_s_ - cand_t0_s_ << " s, " << cand_misses_ << " misses";
            sot_ready_ = false;
            missed_ = 0;
            set_state(TrackState::NONE, os.str());
        }
    } else if (best && state_ == TrackState::SEARCH) {
        // 预测已陈旧：重新捕获同新航迹，需再次确认（run 20261101_062614：194 m 外的地面误检
        // 一帧 0.66 即 LOCKED，制导追了过去）
        kf_init(best->box);
        start_candidate("re-detected in SEARCH after " + std::to_string(missed_) + " missed frames");
    } else if (best) {
        // 15. 有检测：correct
        kf_correct(*best);
        clamp_kf_vel();
        if (state_ != TrackState::TRACKING) {
            std::ostringstream os;
            os << "re-detected (" << (src == 2 ? "LightTrack" : "YOLO") << ") after " << missed_
               << " missed frames, score=" << std::fixed
               << std::setprecision(2) << best->conf << " bbox=" << rect_str(best->box)
               << " innov=" << std::setprecision(0) << innov << "px";
            set_state(TrackState::TRACKING, os.str());
        }
        missed_ = 0;
    } else {
        missed_++;
        if (missed_ > search_max_misses_) {
            set_state(TrackState::NONE, "missed " + std::to_string(missed_) + " frames, track deleted");
        } else if (missed_ > lost_max_misses_) {
            set_state(TrackState::SEARCH, "missed " + std::to_string(missed_) + " frames, full-frame search");
        } else {
            set_state(TrackState::LOST, "no detection near prediction, coasting");
        }
    }
    if (state_ == TrackState::NONE) missed_ = 0;

    // 16. 输出卡尔曼 statePost（TRACKING / LOST 发布框）
    const uint8_t status = published_status();
    const bool has_track = state_ != TrackState::NONE;
    cv::Rect track_rect = has_track ? kf_rect(kf_.statePost) : cv::Rect(-1, -1, -1, -1);
    // No measurement and the 3D prediction selected: publish it (the 2D one is what trailed)
    if (has_track && !best && use3) {
        track_rect.x = int(std::lround(pred3.x - track_rect.width / 2.0));
        track_rect.y = int(std::lround(pred3.y - track_rect.height / 2.0));
    }
    // 预测中心已出画面的 LOST 框不发布（下游会把它当成目标位置）
    const bool center_in = has_track &&
        bounds.contains(cv::Point(track_rect.x + track_rect.width / 2, track_rect.y + track_rect.height / 2));
    const bool publish_box = status == RectMsg::STATUS_LOCKED ||
                             (status == RectMsg::STATUS_LOST && center_in);
    const cv::Rect out_rect = publish_box ? track_rect : cv::Rect(-1, -1, -1, -1);
    const float score = best ? (src == 2 ? sot_score_ : best->conf) : 0.0f;
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        result_rect_ = out_rect;
        result_status_ = status;
        result_score_ = score;
        result_stamp_ = msg->header.stamp;
    }

    const double total_ms = ms_since(t_start);
    frames_csv_ << std::fixed << std::setprecision(3) << (this->now() - start_time_).seconds() << ","
                << frame_id_ << "," << state_name(state_) << "," << status_name(status) << ","
                << std::setprecision(3) << score << ","
                << out_rect.x << "," << out_rect.y << "," << out_rect.width << "," << out_rect.height << ","
                << int(best != nullptr) << "," << missed_ << ","
                << std::setprecision(1) << yolo_ms << "," << total_ms << "," << dt * 1000.0 << ","
                << roi.x << "," << roi.y << "," << roi.width << "," << roi.height << ","
                << areas.size() << ","
                << (has_track ? kf_.statePost.at<float>(4) : 0.0f) << ","
                << (has_track ? kf_.statePost.at<float>(5) : 0.0f) << ","
                << innov << "," << ego.x << "," << ego.y << ","
                << (has_track ? kf_.statePost.at<float>(0) : -1.0f) << ","
                << (has_track ? kf_.statePost.at<float>(1) : -1.0f) << ","
                << int(ego_skip) << "," << src << "," << std::setprecision(3) << sot_score_ << ","
                // image stamp + raw matched box: scored against Poligon camera_truth.csv
                << std::setprecision(6) << stamp << "," << dets.size() << ","
                << (best ? best->box.x : -1) << "," << (best ? best->box.y : -1) << ","
                << (best ? best->box.width : -1) << "," << (best ? best->box.height : -1) << ","
                // prediction used for matching (after ego shift + Kalman predict), own pose at capture
                << std::setprecision(1) << (state_ != TrackState::NONE || best ? pred.x + pred.width / 2.0 : -1.0) << ","
                << (state_ != TrackState::NONE || best ? pred.y + pred.height / 2.0 : -1.0) << ","
                << pred.width << "," << pred.height << ","
                << std::setprecision(6) << t_img << "," << int(own_ok) << ","
                << std::setprecision(3) << own.p[0] << "," << own.p[1] << "," << own.p[2] << ","
                << own.v[0] << "," << own.v[1] << "," << own.v[2] << ","
                << std::setprecision(6) << own.q[0] << "," << own.q[1] << "," << own.q[2] << "," << own.q[3] << ","
                // 2D / 3D predictions and the selector, 3D state (NED), verifier on this frame
                << std::setprecision(1) << pred2.x + pred2.width / 2.0 << "," << pred2.y + pred2.height / 2.0 << ","
                << pred3.x << "," << pred3.y << "," << int(use3) << "," << kf3d_.updates() << ","
                << std::setprecision(2) << kf3d_range << "," << ema2_ << "," << ema3_ << ","
                << kf3d_.pos()[0] << "," << kf3d_.pos()[1] << "," << kf3d_.pos()[2] << ","
                << kf3d_.vel()[0] << "," << kf3d_.vel()[1] << "," << kf3d_.vel()[2] << ","
                << verifier_checked_ << "," << verifier_logit_ << ","
                << verifier_box_.x << "," << verifier_box_.y << "," << verifier_box_.width << "," << verifier_box_.height << ","
                << std::setprecision(3) << refine_res_.x << "," << refine_res_.y << ","
                << detector_backend_ << "," << (best && src == 1 ? best->classId : -1) << ","
                << n_other_ << "," << other_cls_ << "," << other_conf_ << ",";
    {
        const bool m = best && src == 1 && best->verdict >= 0;
        frames_csv_ << std::setprecision(1) << (m ? best->drone_pct : -1.0f) << ","
                    << (m ? best->top_other_class : -1) << "," << (m ? best->top_other_pct : -1.0f) << ","
                    << (m ? verdict_name(DroneVerdict(best->verdict)) : "") << "\n";
    }
    for (const auto& d : frame_dets_) {
        const bool matched = best && src == 1 && d.box == best->box && d.conf == best->conf;
        if (d.verdict >= 0 && d.verdict < 3) ++verdict_counts_[d.verdict];
        dets_csv_ << std::fixed << frame_id_ << "," << std::setprecision(3) << (this->now() - start_time_).seconds() << ","
                  << std::setprecision(6) << stamp << "," << state_name(state_) << "," << d.classId << ","
                  << std::setprecision(4) << d.conf << "," << d.box.x << "," << d.box.y << "," << d.box.width << ","
                  << d.box.height << "," << std::setprecision(1) << d.drone_pct << "," << d.top_other_class << ","
                  << d.top_other_pct << "," << (d.verdict >= 0 ? verdict_name(DroneVerdict(d.verdict)) : "") << ","
                  << int(matched) << "\n";
    }
    if (frame_id_ % 30 == 0) dets_csv_.flush();
    // refiner input: own attitude of this frame for the next one's angular rate
    if (own_ok) {
        R_prev_own_ = own.R_b2n;
        t_prev_own_ = t_img;
    } else {
        t_prev_own_ = -1.0;
    }
    if (frame_id_ % 30 == 0) frames_csv_.flush();

    // 训练数据：原始图像（绘制前）
    if (dump_csv_.is_open() && has_track && frame_id_ % dump_stride_ == 0) {
        std::ostringstream name;
        name << "f" << std::setw(7) << std::setfill('0') << frame_id_ << ".jpg";
        cv::imwrite(dump_dir_ + "/images/" + name.str(), frame, {cv::IMWRITE_JPEG_QUALITY, 92});
        dump_csv_ << name.str() << "," << std::fixed << std::setprecision(3) << stamp << ","
                  << state_name(state_) << "," << src << "," << score << ","
                  << out_rect.x << "," << out_rect.y << "," << out_rect.width << "," << out_rect.height << "\n";
    }

    // 17. 绘制：搜索区域灰色；TRACKING 绿、LOST 黄、SEARCH 橙（预测框）
    for (const auto& a : areas) {
        cv::rectangle(frame, a, cv::Scalar(160, 160, 160), 1);
    }
    // every aerial detection: "DRONE 87.4%" green / "NOANIQ 42.0%" yellow / "DRONE EMAS (bird 72.1%)" red
    for (const auto& d : frame_dets_) {
        if (d.verdict < 0) continue;
        static const cv::Scalar vcol[3] = {cv::Scalar(0, 200, 0), cv::Scalar(0, 220, 255), cv::Scalar(0, 0, 255)};
        const cv::Scalar& c = vcol[std::clamp(d.verdict, 0, 2)];
        std::ostringstream t;
        t << std::fixed << std::setprecision(1);
        if (d.verdict == int(DroneVerdict::NOT_DRONE)) {
            t << "DRONE EMAS";
            if (d.top_other_class >= 0) {
                t << " (" << (d.top_other_class < int(aerial_class_names_.size()) ? aerial_class_names_[d.top_other_class]
                                                                                 : std::to_string(d.top_other_class))
                  << ' ' << d.top_other_pct << "%)";
            }
        } else {
            t << verdict_name(DroneVerdict(d.verdict)) << ' ' << d.drone_pct << '%';
        }
        cv::rectangle(frame, d.box, c, 1);
        cv::putText(frame, t.str(), cv::Point(d.box.x, std::max(12, d.box.y - 4)), cv::FONT_HERSHEY_SIMPLEX, 0.45, c, 1);
    }
    cv::Scalar color(0, 0, 255);
    switch (state_) {
    case TrackState::TRACKING: color = cv::Scalar(0, 255, 0); break;
    case TrackState::LOST:     color = cv::Scalar(0, 255, 255); break;
    case TrackState::SEARCH:   color = cv::Scalar(0, 140, 255); break;
    case TrackState::CANDIDATE: color = cv::Scalar(255, 0, 255); break;
    default: break;
    }
    if (has_track) {
        // OBJECT box: the found object with margin (cyan); LOCK box inside it: the tracked
        // target (corner brackets + centre cross), green while TRACKING
        const cv::Rect2d img(0, 0, frame.cols, frame.rows);
        const double ow = std::max(track_rect.width * 2.0, track_rect.width + 28.0);
        const double oh = std::max(track_rect.height * 2.0, track_rect.height + 28.0);
        const cv::Point2d c(track_rect.x + track_rect.width / 2.0, track_rect.y + track_rect.height / 2.0);
        const cv::Rect obj = cv::Rect2d(c.x - ow / 2.0, c.y - oh / 2.0, ow, oh) & img;
        const cv::Scalar cyan(255, 200, 0);
        cv::rectangle(frame, obj, cyan, 1);
        cv::putText(frame, "OBJECT", cv::Point(obj.x, std::max(12, obj.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cyan, 1);
        const cv::Rect lk = cv::Rect(track_rect) & cv::Rect(img);
        const int k = std::max(3, std::min(lk.width, lk.height) / 3);
        const cv::Point tl = lk.tl(), br = lk.br();
        const cv::Point corners[4] = {tl, {br.x, tl.y}, {tl.x, br.y}, br};
        for (const auto& p : corners) {
            const int dx = p.x == tl.x ? k : -k, dy = p.y == tl.y ? k : -k;
            cv::line(frame, p, p + cv::Point(dx, 0), color, 2);
            cv::line(frame, p, p + cv::Point(0, dy), color, 2);
        }
        const cv::Point cc(int(c.x), int(c.y));
        cv::line(frame, cc - cv::Point(4, 0), cc + cv::Point(4, 0), color, 1);
        cv::line(frame, cc - cv::Point(0, 4), cc + cv::Point(0, 4), color, 1);
        cv::putText(frame, state_ == TrackState::TRACKING ? "LOCK" : "LOCK?",
                    cv::Point(obj.x, std::min(frame.rows - 4, obj.y + obj.height + 14)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1);
    }
    std::ostringstream label;
    label << state_name(state_);
    if (src == 2) label << " (LightTrack " << sot_streak_ << ")";
    if (missed_ > 0) label << " missed " << missed_;
    label << "  score " << std::fixed << std::setprecision(2) << score;
    cv::putText(frame, label.str(), cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2);

    std::string frameLabel = "FPS: " + std::to_string(1000.0 / std::max(total_ms, 1e-3)).substr(0, 5);
    cv::putText(frame, frameLabel, cv::Point(20, 80), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);

    if (headless_) {
        // A 1080p BGR copy per frame is ~6 MB of serialization: only pay it when someone watches
        if (annotated_image_publisher_->get_subscription_count() == 0) return;
        annotated_image_publisher_->publish(
            *cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, frame).toImageMsg());
    } else {
        cv::namedWindow("Result", cv::WINDOW_NORMAL);
        cv::resizeWindow("Result", 640, 640);
        cv::imshow("Result", frame);
        cv::waitKey(1);
    }
}
