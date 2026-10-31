#pragma once

#include <opencv2/core/mat.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>

#include <px4_msgs/msg/vehicle_global_position.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>

#include <fstream>
#include <mutex>
#include <thread>

#include "LightTrack.h"
#include <px4_msgs/msg/sensor_gps.hpp>

#include "uav_common_msg/msg/rect_msg.hpp"

#include "yolo_detector.hpp"


class UavTopicSubscrib : public rclcpp::Node
{

    public:
        UavTopicSubscrib();
        // 析构函数释放资源
        ~UavTopicSubscrib();


    private:
        using RectMsg = uav_common_msg::msg::RectMsg;

        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr uav_image_sub_;

        rclcpp::Publisher<RectMsg>::SharedPtr uav_detect_result_publisher_;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr annotated_image_publisher_;  // 仅 headless
        bool headless_ = false;

        /************************锁定状态机************************/
        // SEARCHING → CANDIDATE（YOLO 连续确认）→ LOCKED（LightTrack 跟踪）→ 丢失回 SEARCHING
        uint8_t lock_status_ = RectMsg::STATUS_SEARCHING;
        cv::Rect candidate_rect_;
        int candidate_confirms_ = 0;
        int candidate_misses_ = 0;      // CANDIDATE 期间连续漏检帧数
        int frames_since_verify_ = 0;   // LOCKED 后距离上次 YOLO 复核的帧数
        int verify_misses_ = 0;         // 连续复核失败次数
        int frame_id_ = 0;
        rclcpp::Time lock_time_;
        cv::Rect last_seen_rect_;        // 最近一次确认的目标框（YOLO 或正常跟踪）
        int frames_since_seen_ = 1 << 20;

        // 参数
        double det_score_thresh_ = 0.6;  // 进入 CANDIDATE（发现新目标）所需的 YOLO 置信度
        // 滞回：CANDIDATE 期间同一目标的确认帧只需此置信度。远处小目标得分在 0.6 上下抖动，
        // 单阈值下一帧低于 0.6 即被当作漏检。低于检测器 confThreshold(0.4) 无效
        double det_confirm_thresh_ = 0.4;
        int lock_confirm_frames_ = 3;    // 连续多少帧 YOLO 确认后才锁定
        int lock_max_misses_ = 2;        // 确认期间允许的连续漏检帧数
        // ROI 检测：有先验位置时在其周围裁 roi_size（至少 roi_context 倍目标尺寸）的原分辨率窗口检测，
        // 未检出再退回全图。丢失后 roi_hold_frames 帧内仍以最后位置为先验
        int roi_size_ = 640;
        double roi_context_ = 6.0;
        int roi_hold_frames_ = 30;
        // 丢失后（SEARCHING 且仍在 roi_hold_frames 内）ROI 未检出时，每 N 帧才退回一次全图检测，
        // 避免每帧 ROI + 全图两次推理。CANDIDATE 期间始终退回全图。1 = 每帧都退回
        int roi_fallback_interval_ = 2;
        // 相邻确认帧 bbox 中心最大位移（以 bbox 尺寸为单位）；机体俯仰时目标每帧可移动 60+ px，
        // 小目标的 IoU 会直接为 0，所以用中心距离而不是 IoU
        double lock_max_shift_ = 2.5;
        // 中心位移下限（px）：10 px 的目标按比例只有 25 px，跟不上 60+ px/帧 的机体俯仰
        double min_shift_px_ = 64.0;
        double track_min_score_ = 0.3;   // LightTrack 置信度低于此值视为丢失（实测锁定时恒为 ~1.0）
        // 跟踪框尺寸超过最近一次 YOLO 确认尺寸的 N 倍 → 立即 YOLO 复核，复核失败直接解锁。
        // 实测 LightTrack 会贴到背景上 0.7 s 内从 224px 涨到 1439px，而 track_score 仍为 ~0.97
        double max_size_growth_ = 2.5;
        cv::Rect ref_rect_;              // 最近一次 YOLO 确认的目标框
        double max_peak_jump_ = 7.0;     // LightTrack 相邻帧响应峰值最大格距（实测正常跟踪可达 6.4）
        int verify_interval_ = 15;       // LOCKED 时每 N 帧用 YOLO 复核一次
        int verify_max_misses_ = 3;      // 连续复核失败 N 次 → 解锁
        double stale_timeout_s_ = 0.3;   // 超过此时间无相机帧 → 不再发布旧 bbox

        /************************发布线程共享数据（mutex 保护）************************/
        std::mutex result_mutex_;
        cv::Rect result_rect_{-1, -1, -1, -1};
        uint8_t result_status_ = RectMsg::STATUS_SEARCHING;
        float result_score_ = 0.0f;
        builtin_interfaces::msg::Time result_stamp_;
        rclcpp::Time last_frame_rx_;
        bool got_frame_ = false;

        /************************日志************************/
        std::string log_dir_;
        std::mutex log_mutex_;       // log_event 由图像回调和发布线程共同调用
        std::ofstream events_log_;   // detector_events.log：锁定/丢失等事件
        std::ofstream frames_csv_;   // detector_frames.csv：每帧一行
        rclcpp::Time start_time_;
        void log_event(const std::string& text);
        void set_status(uint8_t status, const std::string& reason);

        /************************LightTrack跟踪部分************************/
        std::unique_ptr<LightTrack> siam_tracker;

        /************************YOLO Detector 资源成员变量************************/

        // 初始化 YOLO Detector 的函数
        void initTensorRT();

        std::unique_ptr<YoloDetector> yolo_detector_;
        std::string yolo_model_path_;


        /**************************************************/
        std::thread uav_detect_result_thread_;

        void uav_detect_result_loop();
        void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);
        bool best_detection(const std::vector<Detection>& dets, const cv::Rect& frame_bounds,
                            const cv::Rect& near, Detection& out) const;
        bool pick_search_detection(const std::vector<Detection>& dets, const cv::Rect& frame_bounds,
                                   Detection& out) const;
        std::vector<Detection> detect_roi(const cv::Mat& frame, const cv::Rect& around, cv::Rect& roi) const;
        void start_tracking(const cv::Mat& frame, const cv::Rect& rect);
        static double iou(const cv::Rect& a, const cv::Rect& b);
        static double center_dist(const cv::Rect& a, const cv::Rect& b);
        bool near_target(const cv::Rect& r, const cv::Rect& ref) const;
        bool same_candidate(const cv::Rect& r) const;
        bool is_known_target(const cv::Rect& r, cv::Rect& ref) const;
        void cxy_wh_2_rect(const cv::Point& pos, const cv::Point2f& sz, cv::Rect &rect);
};
