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

const char* status_name(uint8_t s)
{
    switch (s) {
    case uav_common_msg::msg::RectMsg::STATUS_SEARCHING: return "SEARCHING";
    case uav_common_msg::msg::RectMsg::STATUS_CANDIDATE: return "CANDIDATE";
    case uav_common_msg::msg::RectMsg::STATUS_LOCKED:    return "LOCKED";
    case uav_common_msg::msg::RectMsg::STATUS_NO_CAMERA: return "NO_CAMERA";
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
    // 配置并初始化 YOLO 检测器
    DetectorConfig config;
    config.modelPath = yolo_model_path_;
    config.confThreshold = 0.4f;
    config.iouThreshold = 0.45f;
    config.inputWidth = 640;
    config.inputHeight = 640;

    try {
        RCLCPP_INFO(this->get_logger(), "Initializing YOLO Detector from: %s", config.modelPath.c_str());
        yolo_detector_ = std::make_unique<YoloDetector>(config);
        RCLCPP_INFO(this->get_logger(), "YOLO Detector Initialized Successfully.");
    } catch (const std::exception& e) {
        RCLCPP_ERROR(this->get_logger(), "Failed to initialize YOLO Detector: %s", e.what());
    }
}

UavTopicSubscrib::~UavTopicSubscrib()
{
    if (uav_detect_result_thread_.joinable()) {
        uav_detect_result_thread_.join();
    }
    log_event("detector node stopped");
}

UavTopicSubscrib::UavTopicSubscrib() : Node("uav_vision_dectect")
{
    start_time_ = this->now();

    /***********************************局部跟踪器初始化***********************************/
    // 模型路径参数，默认指向随包安装的 share/uav_vision_dectect/model/
    // LightTrack 路径不带扩展名，LightTrack 内部会追加 ".onnx"
    const std::string model_dir =
        ament_index_cpp::get_package_share_directory("uav_vision_dectect") + "/model";
    yolo_model_path_ = this->declare_parameter(
        "yolo_model_path", model_dir + "/yolov5/GDUT_UAV.onnx");
    std::string init_model = this->declare_parameter(
        "lighttrack_init_model", model_dir + "/light_track/lighttrack_init");
    std::string update_model = this->declare_parameter(
        "lighttrack_update_model", model_dir + "/light_track/lighttrack_update");
    // headless=true：不弹 OpenCV 窗口，改为发布标注图像到 /camera_detect_image
    headless_ = this->declare_parameter("headless", false);

    det_score_thresh_    = this->declare_parameter("det_score_thresh", det_score_thresh_);
    det_confirm_thresh_  = this->declare_parameter("det_confirm_thresh", det_confirm_thresh_);
    roi_size_            = this->declare_parameter("roi_size", roi_size_);
    roi_context_         = this->declare_parameter("roi_context", roi_context_);
    roi_hold_frames_     = this->declare_parameter("roi_hold_frames", roi_hold_frames_);
    roi_fallback_interval_ = std::max(1, int(this->declare_parameter("roi_fallback_interval", roi_fallback_interval_)));
    lock_confirm_frames_ = this->declare_parameter("lock_confirm_frames", lock_confirm_frames_);
    lock_max_misses_     = this->declare_parameter("lock_max_misses", lock_max_misses_);
    lock_max_shift_      = this->declare_parameter("lock_max_shift", lock_max_shift_);
    min_shift_px_        = this->declare_parameter("min_shift_px", min_shift_px_);
    track_min_score_     = this->declare_parameter("track_min_score", track_min_score_);
    max_peak_jump_       = this->declare_parameter("max_peak_jump", max_peak_jump_);
    max_size_growth_     = this->declare_parameter("max_size_growth", max_size_growth_);
    verify_interval_     = this->declare_parameter("verify_interval", verify_interval_);
    verify_max_misses_   = this->declare_parameter("verify_max_misses", verify_max_misses_);
    stale_timeout_s_     = this->declare_parameter("stale_timeout_s", stale_timeout_s_);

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
    frames_csv_ << "t_s,frame,status,score,x,y,w,h,yolo_ms,track_ms,total_ms,roi\n";

    std::ostringstream params;
    params << "detector node started | det_score_thresh=" << det_score_thresh_
           << " det_confirm_thresh=" << det_confirm_thresh_
           << " roi_size=" << roi_size_
           << " roi_context=" << roi_context_
           << " roi_hold_frames=" << roi_hold_frames_
           << " roi_fallback_interval=" << roi_fallback_interval_
           << " lock_confirm_frames=" << lock_confirm_frames_
           << " lock_max_misses=" << lock_max_misses_
           << " lock_max_shift=" << lock_max_shift_
           << " min_shift_px=" << min_shift_px_
           << " track_min_score=" << track_min_score_
           << " max_peak_jump=" << max_peak_jump_
           << " max_size_growth=" << max_size_growth_
           << " verify_interval=" << verify_interval_
           << " verify_max_misses=" << verify_max_misses_
           << " stale_timeout_s=" << stale_timeout_s_
           << " | logs: " << log_dir_;
    log_event(params.str());

    siam_tracker = std::make_unique<LightTrack>(init_model.c_str(), update_model.c_str());
    siam_tracker->max_peak_jump = (float)max_peak_jump_;

    /***********************************初始化TensorRT***********************************/
    initTensorRT();
    if (!yolo_detector_) {
        log_event("ERROR: YOLO model failed to load, target can never be locked");
    }


    /***********************************话题订阅***********************************/
    uav_image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/camera/image",
        10,
        std::bind(&UavTopicSubscrib::image_callback, this, std::placeholders::_1)
    );

    RCLCPP_INFO(this->get_logger(), "------------uav_topic_subscrib------------");

    uav_detect_result_publisher_ = this->create_publisher<RectMsg>("/camera_detect_result", 10);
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

void UavTopicSubscrib::set_status(uint8_t status, const std::string& reason)
{
    if (status == lock_status_) return;

    std::ostringstream os;
    os << status_name(lock_status_) << " -> " << status_name(status) << " | " << reason;
    if (lock_status_ == RectMsg::STATUS_LOCKED) {
        os << " | lock held " << std::fixed << std::setprecision(2)
           << (this->now() - lock_time_).seconds() << "s";
    }
    if (status == RectMsg::STATUS_LOCKED) {
        lock_time_ = this->now();
        frames_since_verify_ = 0;
        verify_misses_ = 0;
    }
    if (status != RectMsg::STATUS_CANDIDATE) {
        candidate_confirms_ = 0;
        candidate_misses_ = 0;
    }
    lock_status_ = status;
    log_event(os.str());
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

// 两框是否为同一目标：中心位移 <= max(lock_max_shift 倍 bbox 尺寸, min_shift_px)
bool UavTopicSubscrib::near_target(const cv::Rect& r, const cv::Rect& ref) const
{
    const double size = std::max({r.width, r.height, ref.width, ref.height});
    return center_dist(r, ref) <= std::max(lock_max_shift_ * size, min_shift_px_);
}

bool UavTopicSubscrib::same_candidate(const cv::Rect& r) const
{
    return near_target(r, candidate_rect_);
}

// 是否为已知目标（滞回适用）：CANDIDATE 时与候选框相近；刚丢失（SEARCHING 且在 roi_hold_frames 内）
// 时与最后位置相近。ref 返回用于比较距离的参考框
bool UavTopicSubscrib::is_known_target(const cv::Rect& r, cv::Rect& ref) const
{
    if (lock_status_ == RectMsg::STATUS_CANDIDATE) {
        ref = candidate_rect_;
    } else if (lock_status_ == RectMsg::STATUS_SEARCHING && frames_since_seen_ <= roi_hold_frames_) {
        ref = last_seen_rect_;
    } else {
        return false;
    }
    return near_target(r, ref);
}

// 选 near 半径内中心最近的检测框（LOCKED 复核用，阈值取检测器的 confThreshold）。
// 原先要求与跟踪框重叠：机动时跟踪框落后目标 ~1 个 bbox，YOLO 明明检出却复核失败，
// 1.5 s 内解锁再立即重新锁定；改用中心距离后由下方漂移校正重新初始化跟踪器。
// 取最近而不是置信度最高：大目标半径可达数百 px，半径内的其它物体可能得分更高
bool UavTopicSubscrib::best_detection(const std::vector<Detection>& dets, const cv::Rect& frame_bounds,
                                      const cv::Rect& near, Detection& out) const
{
    bool found = false;
    double best_dist = 0.0;
    for (const auto& det : dets) {
        cv::Rect box = det.box & frame_bounds;
        if (box.area() < 10) continue;
        if (!near_target(box, near)) continue;
        const double d = center_dist(box, near);
        if (!found || d < best_dist) {
            out = det;
            out.box = box;
            best_dist = d;
            found = true;
        }
    }
    return found;
}

// SEARCHING / CANDIDATE 选框（滞回）：已知目标（当前候选 / 刚丢失的目标）只需 det_confirm_thresh，
// 新目标需 det_score_thresh。已知目标优先，其中取中心最近的；新目标取置信度最高的
bool UavTopicSubscrib::pick_search_detection(const std::vector<Detection>& dets, const cv::Rect& frame_bounds,
                                             Detection& out) const
{
    bool found = false, found_known = false;
    double best_dist = 0.0;
    for (const auto& det : dets) {
        cv::Rect box = det.box & frame_bounds;
        if (box.area() < 10) continue;
        cv::Rect ref;
        const bool known = is_known_target(box, ref);
        if (det.conf < (known ? det_confirm_thresh_ : det_score_thresh_)) continue;
        const double d = known ? center_dist(box, ref) : 0.0;
        const bool better = !found ||
                            (known && !found_known) ||
                            (known && found_known && d < best_dist) ||
                            (!known && !found_known && det.conf > out.conf);
        if (better) {
            out = det;
            out.box = box;
            best_dist = d;
            found = true;
            found_known = known;
        }
    }
    return found;
}

// 以 around 为中心在原图上裁 ROI 检测。全图送入 640 输入时 1920x1080 被缩小 3 倍，
// 远处 28x16 的目标只剩 ~9x5 px，YOLO 得分在阈值附近抖动；ROI 为 640 时不缩放
std::vector<Detection> UavTopicSubscrib::detect_roi(const cv::Mat& frame, const cv::Rect& around, cv::Rect& roi) const
{
    const int side = std::max(roi_size_, int(roi_context_ * std::max(around.width, around.height)));
    const int w = std::min(side, frame.cols);
    const int h = std::min(side, frame.rows);
    const int cx = around.x + around.width / 2;
    const int cy = around.y + around.height / 2;
    roi = cv::Rect(std::clamp(cx - w / 2, 0, frame.cols - w), std::clamp(cy - h / 2, 0, frame.rows - h), w, h);

    std::vector<Detection> dets = yolo_detector_->detect(frame(roi));
    for (auto& det : dets) {
        det.box += roi.tl();
    }
    return dets;
}

void UavTopicSubscrib::start_tracking(const cv::Mat& frame, const cv::Rect& rect)
{
    Bbox box;
    box.x0 = rect.x;
    box.y0 = rect.y;
    box.x1 = rect.x + rect.width;
    box.y1 = rect.y + rect.height;
    siam_tracker->init(frame.data, box, frame.rows, frame.cols);
}

void UavTopicSubscrib::image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
{
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        last_frame_rx_ = this->now();
        got_frame_ = true;
    }
    frame_id_++;

    // ===========================
    // 1. 图像转换 (cv_bridge)
    // ===========================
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

    const int64 t_start = cv::getTickCount();
    double yolo_ms = 0.0, track_ms = 0.0;
    cv::Rect result_rect(-1, -1, -1, -1);
    float score = 0.0f;
    cv::Rect roi;            // 本帧 YOLO 使用的 ROI（空 = 未用 ROI）
    bool roi_hit = false;    // 目标是否由 ROI 检测得到
    frames_since_seen_++;

    // ===========================
    // 2. 锁定状态机
    // ===========================
    if (lock_status_ != RectMsg::STATUS_LOCKED)
    {
        // ---- SEARCHING / CANDIDATE：有先验位置时先 ROI 检测，未检出再全图；连续确认后锁定 ----
        Detection best{};
        bool found = false;
        if (yolo_detector_) {
            const int64 t = cv::getTickCount();
            const cv::Rect* prior = nullptr;
            if (lock_status_ == RectMsg::STATUS_CANDIDATE) {
                prior = &candidate_rect_;
            } else if (frames_since_seen_ <= roi_hold_frames_) {
                prior = &last_seen_rect_;
            }
            if (prior) {
                found = roi_hit = pick_search_detection(detect_roi(frame, *prior, roi), bounds, best);
            }
            // ROI 未检出时退回全图。ROI 已覆盖全图则不必重复推理；刚丢失时按 roi_fallback_interval 降频
            const bool roi_is_full = roi == bounds;
            const bool fallback_due = !prior || lock_status_ == RectMsg::STATUS_CANDIDATE ||
                                      frames_since_seen_ % roi_fallback_interval_ == 0;
            if (!found && !roi_is_full && fallback_due) {
                found = pick_search_detection(yolo_detector_->detect(frame), bounds, best);
            }
            yolo_ms = ms_since(t);
        }

        if (found) {
            score = best.conf;
            last_seen_rect_ = best.box;
            frames_since_seen_ = 0;
            const bool same_target = lock_status_ == RectMsg::STATUS_CANDIDATE &&
                                     same_candidate(best.box);
            if (same_target) {
                candidate_confirms_++;
                candidate_misses_ = 0;
            } else {
                std::ostringstream os;
                os << "YOLO detected target score=" << std::fixed << std::setprecision(2) << best.conf
                   << " bbox=" << rect_str(best.box) << ", confirming 1/" << lock_confirm_frames_;
                if (lock_status_ == RectMsg::STATUS_CANDIDATE) {
                    // 与上一候选框相距太远：视为新目标，重新计数
                    std::ostringstream jm;
                    jm << "candidate jumped to a different object (" << rect_str(candidate_rect_)
                       << " -> " << rect_str(best.box) << "), restarting confirmation";
                    log_event(jm.str());
                }
                set_status(RectMsg::STATUS_CANDIDATE, os.str());
                candidate_confirms_ = 1;
                candidate_misses_ = 0;
            }
            candidate_rect_ = best.box;

            if (candidate_confirms_ >= lock_confirm_frames_) {
                start_tracking(frame, best.box);
                ref_rect_ = best.box;
                std::ostringstream os;
                os << "TARGET LOCKED after " << candidate_confirms_ << " consecutive YOLO confirmations, score="
                   << std::fixed << std::setprecision(2) << best.conf << " bbox=" << rect_str(best.box);
                set_status(RectMsg::STATUS_LOCKED, os.str());
                result_rect = best.box;
            }
        } else if (lock_status_ == RectMsg::STATUS_CANDIDATE &&
                   ++candidate_misses_ > lock_max_misses_) {
            std::ostringstream os;
            os << "candidate not confirmed (" << candidate_confirms_ << "/" << lock_confirm_frames_
               << " frames), back to search";
            set_status(RectMsg::STATUS_SEARCHING, os.str());
        }
    }
    else
    {
        // ---- LOCKED：LightTrack 跟踪 + 周期性 YOLO 复核 ----
        const int64 t = cv::getTickCount();
        siam_tracker->track(frame.data);
        track_ms = ms_since(t);

        cv::Rect rect;
        cxy_wh_2_rect(siam_tracker->target_pos, siam_tracker->target_sz, rect);
        rect &= bounds;
        score = siam_tracker->track_score;
        // target_pos_change() 内部维护上一帧位置，需每帧调用
        const bool jumped = siam_tracker->target_pos_change();

        std::string lost_reason;
        if (rect.area() <= 0) {
            lost_reason = "tracker box left the image";
        } else if (score < track_min_score_) {
            std::ostringstream os;
            os << "tracker score " << std::fixed << std::setprecision(2) << score
               << " < track_min_score " << track_min_score_;
            lost_reason = os.str();
        } else if (jumped) {
            std::ostringstream os;
            os << "tracker response peak jumped " << std::fixed << std::setprecision(1)
               << siam_tracker->last_peak_jump << " cells > max_peak_jump " << max_peak_jump_;
            lost_reason = os.str();
        }

        // 跟踪框相对最近一次 YOLO 确认尺寸暴涨：多半是贴到了背景上，立即复核
        const bool grew = ref_rect_.area() > 0 &&
                          (rect.width > max_size_growth_ * ref_rect_.width ||
                           rect.height > max_size_growth_ * ref_rect_.height);
        const bool verify_due = ++frames_since_verify_ >= verify_interval_;

        if (lost_reason.empty() && yolo_detector_ && (verify_due || grew)) {
            frames_since_verify_ = 0;
            const int64 ty = cv::getTickCount();
            std::vector<Detection> results = detect_roi(frame, rect, roi);
            yolo_ms = ms_since(ty);

            Detection v{};
            if (best_detection(results, bounds, rect, v)) {
                roi_hit = true;
                if (verify_misses_ > 0) {
                    log_event("YOLO re-confirmed locked target");
                }
                verify_misses_ = 0;
                ref_rect_ = v.box;
                // 跟踪框漂移：用 YOLO 框重新初始化跟踪器
                if (iou(v.box, rect) < 0.5) {
                    std::ostringstream os;
                    os << "tracker drift corrected: track=" << rect_str(rect) << " yolo=" << rect_str(v.box)
                       << " iou=" << std::fixed << std::setprecision(2) << iou(v.box, rect);
                    log_event(os.str());
                    start_tracking(frame, v.box);
                    rect = v.box;
                }
            } else if (grew) {
                std::ostringstream os;
                os << "tracker box grew to " << rect.width << "x" << rect.height << " (> "
                   << max_size_growth_ << "x last YOLO-confirmed " << ref_rect_.width << "x"
                   << ref_rect_.height << ") and YOLO found no target in it";
                lost_reason = os.str();
            } else {
                verify_misses_++;
                std::ostringstream os;
                os << "YOLO could not confirm locked target (" << verify_misses_ << "/"
                   << verify_max_misses_ << ")";
                log_event(os.str());
                if (verify_misses_ >= verify_max_misses_) {
                    lost_reason = "YOLO failed to confirm target " + std::to_string(verify_misses_) + " times";
                }
            }
        }

        if (lost_reason.empty()) {
            result_rect = rect;
            last_seen_rect_ = rect;
            frames_since_seen_ = 0;
        } else {
            set_status(RectMsg::STATUS_SEARCHING, "LOCK LOST: " + lost_reason);
        }
    }

    // ===========================
    // 3. 结果交给发布线程
    // ===========================
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        result_rect_ = result_rect;
        result_status_ = lock_status_;
        result_score_ = score;
        result_stamp_ = msg->header.stamp;
    }

    const double total_ms = ms_since(t_start);
    frames_csv_ << std::fixed << std::setprecision(3) << (this->now() - start_time_).seconds() << ","
                << frame_id_ << "," << status_name(lock_status_) << ","
                << std::setprecision(3) << score << ","
                << result_rect.x << "," << result_rect.y << "," << result_rect.width << "," << result_rect.height << ","
                << std::setprecision(1) << yolo_ms << "," << track_ms << "," << total_ms << ","
                << int(roi_hit) << "\n";
    if (frame_id_ % 30 == 0) frames_csv_.flush();

    // ===========================
    // 4. 绘制与显示
    // ===========================
    if (roi.area() > 0) {
        cv::rectangle(frame, roi, cv::Scalar(160, 160, 160), 1);
    }
    cv::Scalar color(0, 0, 255);
    std::ostringstream label;
    label << status_name(lock_status_);
    if (lock_status_ == RectMsg::STATUS_CANDIDATE) {
        label << " " << candidate_confirms_ << "/" << lock_confirm_frames_;
        color = cv::Scalar(0, 255, 255);
        cv::rectangle(frame, candidate_rect_, color, 2);
    } else if (lock_status_ == RectMsg::STATUS_LOCKED) {
        color = cv::Scalar(0, 255, 0);
        cv::rectangle(frame, result_rect, color, 2);
    }
    label << "  score " << std::fixed << std::setprecision(2) << score;
    cv::putText(frame, label.str(), cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2);

    std::string frameLabel = "FPS: " + std::to_string(1000.0 / std::max(total_ms, 1e-3)).substr(0, 5);
    cv::putText(frame, frameLabel, cv::Point(20, 80), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 0), 2);

    if (headless_) {
        annotated_image_publisher_->publish(
            *cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, frame).toImageMsg());
    } else {
        cv::namedWindow("Result", cv::WINDOW_NORMAL);
        cv::resizeWindow("Result", 640, 640);
        cv::imshow("Result", frame);
        cv::waitKey(1);
    }
}

// 辅助函数保持不变
void UavTopicSubscrib::cxy_wh_2_rect(const cv::Point& pos, const cv::Point2f& sz, cv::Rect &rect)
{
    rect.x = std::max(0, pos.x - int(sz.x / 2));
    rect.y = std::max(0, pos.y - int(sz.y / 2));
    rect.width = int(sz.x);
    rect.height = int(sz.y);
}
