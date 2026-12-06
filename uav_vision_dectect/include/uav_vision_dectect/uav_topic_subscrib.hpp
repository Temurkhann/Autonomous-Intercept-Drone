#pragma once

#include <opencv2/core/mat.hpp>
#include <opencv2/video/tracking.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cv_bridge/cv_bridge.h>

#include <deque>
#include <fstream>
#include <mutex>
#include <thread>

#include <opencv2/core/matx.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>

#include "uav_common_msg/msg/rect_msg.hpp"
#include "uav_common_msg/msg/target_state_msg.hpp"

#include "yolo_detector.hpp"
#include "aerial_detector.hpp"
#include "LightTrack.h"
#include "target_kf3d.hpp"
#include "target_verifier.hpp"
#include "motion_refiner.hpp"


// 尺度鲁棒的检测-跟踪：每帧在搜索区域内运行 YOLO，卡尔曼滤波平滑并在漏检时外推。
//   NONE     无航迹，整幅图（分块）搜索，取置信度最高的检测初始化航迹
//   TRACKING 本帧有匹配检测，卡尔曼 correct
//   LOST     漏检 1..lost_max_misses 帧，只做预测，搜索区域随漏检帧数扩大
//   SEARCH   漏检 > lost_max_misses 帧，整幅图搜索但仍按预测位置匹配；> search_max_misses 帧删除航迹
class UavTopicSubscrib : public rclcpp::Node
{

    public:
        UavTopicSubscrib();
        ~UavTopicSubscrib();


    private:
        using RectMsg = uav_common_msg::msg::RectMsg;

        // CANDIDATE: a new track (from NONE or SEARCH) that is not published until it is confirmed
        // by reacq_confirm_hits detections with conf >= det_init_thresh within reacq_window frames
        enum class TrackState { NONE, CANDIDATE, TRACKING, LOST, SEARCH };

        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr uav_image_sub_;

        rclcpp::Publisher<RectMsg>::SharedPtr uav_detect_result_publisher_;
        rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr annotated_image_publisher_;  // 仅 headless
        // TargetKF3D state for guidance (intercept point, blind flight), one per camera frame
        rclcpp::Publisher<uav_common_msg::msg::TargetStateMsg>::SharedPtr target_state_publisher_;
        void publish_target_state(double t_img, bool own_ok, bool updated, const cv::Vec3d& p_own);
        bool headless_ = false;

        /************************航迹状态************************/
        TrackState state_ = TrackState::NONE;
        int missed_ = 0;                 // 连续漏检帧数
        int frame_id_ = 0;
        double prev_stamp_s_ = -1.0;     // 上一帧图像时间戳（s），用于 dt
        double frame_dt_s_ = 0.0;        // 最近一帧 dt（日志/帧率）
        rclcpp::Time track_start_;
        // State [cx, cy, ln w, ln h, vx, vy, d(ln w)/dt, d(ln h)/dt], measurement [cx, cy, ln w, ln h].
        // Size is in log space: while closing in, the box grows ~ 1/range (x1.2-1.5 per frame below
        // 10 m), which a constant-velocity model in px could not follow (prediction 55 px vs 70 px
        // true, run 20261101_062614); in log space the growth rate closing_speed/range is near constant.
        cv::KalmanFilter kf_;
        size_t search_tile_ = 0;         // 分块搜索的轮转起点
        // Candidate confirmation (state CANDIDATE)
        int cand_frames_ = 0;            // frames since the candidate was created
        double cand_hits_ = 0.0;         // evidence: 1 per match with conf >= det_init_thresh, reacq_weak_weight per weaker one
        double cand_t0_s_ = 0.0;         // image time the candidate was created
        double cand_last_match_s_ = 0.0; // image time of its last match
        int cand_matches_ = 0;           // matches after the first detection (any conf >= det_conf_thresh in the gate)
        int cand_misses_ = 0;            // consecutive frames without a match

        // 参数（默认值与 config/params.yaml 一致）
        // 检测
        double det_conf_thresh_ = 0.4;   // NONE / SEARCH：低于此置信度的检测丢弃
        double det_init_thresh_ = 0.6;   // NONE 状态下新建航迹所需置信度（防止单帧误检起航迹）
        // TRACKING / LOST：落在预测门限内的检测只需此置信度。近距离（目标在地面背景前）YOLO 分数
        // 常在 0.2-0.4，按 0.4 丢弃后跟踪在 ~11 m 断开（run 20261031_125250）
        double det_track_thresh_ = 0.25;

        /************************单目标跟踪器（LightTrack）桥接 YOLO 漏检************************/
        // 每次 YOLO 匹配（conf >= sot_template_thresh）用检测框重建模板；YOLO 漏检时在上一位置附近
        // 运行 LightTrack，分数够高且中心在预测门限内即作为观测（状态保持 TRACKING / LOCKED）。
        // 连续只靠 LightTrack 的帧数有上限，防止模板漂到背景上
        bool sot_enable_ = true;
        double sot_min_score_ = 0.55;
        double sot_template_thresh_ = 0.4;
        int sot_max_frames_ = 150;       // 30 fps 下 5 s
        double sot_conf_ = 0.5;          // LightTrack 观测在卡尔曼中的等效置信度（观测噪声）
        // Size guard against the last YOLO-confirmed box (not the Kalman prediction: the
        // prediction is corrected by the LightTrack boxes themselves, so a per-frame check
        // against it let the box ratchet from 53 to 700 px on the background, run 20261031_151229)
        double sot_max_growth_ = 1.6;    // max(w,h) of a LightTrack box within [1/g, g] x the YOLO box
        // While closing in the guard widens by the growth expected from the Kalman log-size rate
        // frozen at the template (YOLO-only, so LightTrack boxes cannot ratchet it), up to this bound
        double sot_max_growth_closing_ = 3.0;
        double sot_max_box_frac_ = 0.4;  // reject LightTrack boxes wider/taller than this frame fraction
        double det_max_box_frac_ = 0.0;   // no new track from a detection wider/taller than this frame fraction (0 = off)
        int det_tile_artifact_px_ = 600; // no new track from a box >= this in both w and h (640 px tile artifact; 0 = off)
        long n_big_rejected_ = 0;        // detections dropped by det_max_box_frac
        // Rejected LightTrack boxes tolerated in a row before the template is dropped
        int sot_retry_frames_ = 3;
        // ... only for a template of at least this size (closing in); a small far target keeps
        // the old drop-on-first-rejection (LightTrack drifted onto clutter next to a 4 px target)
        int sot_retry_min_px_ = 20;
        int sot_fail_ = 0;
        cv::Size sot_ref_size_;          // size of the YOLO box the template was built from
        double sot_ref_rate_ = 0.0;      // Kalman d(ln size)/dt when the template was built, 1/s
        double sot_ref_stamp_ = 0.0;     // image time of the template, s
        double frame_stamp_s_ = 0.0;     // image time of the current frame, s
        std::unique_ptr<LightTrack> sot_;
        bool sot_ready_ = false;
        int sot_streak_ = 0;             // 连续只靠 LightTrack 的帧数
        float sot_score_ = 0.0f;         // 本帧 LightTrack 分数（日志）
        void sot_init(const cv::Mat& frame, const cv::Rect& box);
        bool sot_track(const cv::Mat& frame, const cv::Rect& pred, double gate, Detection& out);

        /************************训练数据导出（可选）************************/
        // dump_dir 非空：有航迹时每 dump_stride 帧保存原始图像（不含标注）+ dump.csv（框、来源）
        std::string dump_dir_;
        int dump_stride_ = 3;
        std::ofstream dump_csv_;
        // 搜索区域：跟踪时以预测位置为中心，边长 max(w,h) * (roi_base + roi_per_miss * missed)，不小于 roi_min_px
        double roi_base_ = 2.0;
        double roi_per_miss_ = 0.5;
        int roi_min_px_ = 640;           // = YOLO 输入：更小的 ROI 被放大后目标检不出（实测 <=96 px 命中 16%）
        // The ROI is scaled so the target is at most this size in the YOLO input: GDUT_UAV is trained on
        // small drones and missed a 64 px target with nothing else in view. Offline, 400 rendered frames:
        // 40-55 px hit 28% -> 64%, 55-80 px 34% -> 63% (conf >= 0.6: 6% -> 46%), box width 0.6 -> 1.2 of
        // the true width. <= 0 disables
        int roi_max_target_px_ = 12;
        // NONE / SEARCH (tiles): one whole-frame pass (scaled to 640) in the tile rotation, for a close
        // target the native tiles miss (40-110 px target at 10 m undetected for 40 s, run 20261101_113735)
        bool search_full_frame_ = true;
        // NONE / SEARCH: one extra whole-frame pass EVERY frame, the frame scaled by this factor (and padded to
        // the 640 input), on top of the tile rotation. A close target (200-500 px) is split by the native tiles
        // and seen at 1/7 of the frames; at ~0.4 it is ~120 px, the size the model scores best, and the empty
        // scene / faces give few false positives (offline, DroneTest6 76-106 s).
        // 0 = off. Costs one extra inference per frame
        double search_downscale_ = 0.0;
        // 匹配门限：检测中心与预测中心距离 <= gate_factor * side / 2，
        // side = max(w,h) * (roi_base + roi_per_miss * missed)，限制在 [gate_min_px, gate_max_px]。
        // 不再用 roi_min_px（=YOLO 输入 640）：1080p 下 320 px 的门限让 21 px 目标的航迹跳到
        // 250 px 外 7 px 的地面误检（run 20261031_183637）；SEARCH 中 missed 增大使门限超过整幅图
        double gate_factor_ = 1.0;
        int gate_min_px_ = 160;
        int gate_max_px_ = 480;
        // 尺寸门限：检测框 max(w,h) 与预测框之比在 [1/g, g] 内（小目标另加 match_size_tol_px 的绝对容差）
        double match_max_size_ratio_ = 2.5;
        double match_size_tol_px_ = 6.0;
        // No match in the gate: take a YOLO box with conf >= recover_conf within
        // recover_gate_factor x gate (size-checked) before trying LightTrack. <= 1 disables
        double recover_gate_factor_ = 2.5;
        double recover_conf_ = 0.5;
        double image_latency_s_ = 0.017; // image stamp (arrival) - capture time; attitude at capture
        double gate_radius() const;
        bool size_ok(const cv::Rect& box, const cv::Rect& pred) const;
        // LightTrack 框的宽高比与模板之比在 [1/r, r] 内；贴边（被画面裁剪）的框拒绝
        double sot_max_aspect_change_ = 2.0;
        // 整幅图搜索：full = 整幅图缩放到 640 一次推理；tiles = 按 roi 原分辨率分块（SAHI），
        // 每帧轮转处理 search_tiles_per_frame 块，以保证帧率
        std::string search_mode_ = "tiles";
        int search_tile_px_ = 640;
        double search_tile_overlap_ = 0.2;
        int search_tiles_per_frame_ = 1; // 2 块 ≈ 34 ms/帧，帧率低于 25
        // 状态切换
        int lost_max_misses_ = 10;       // 漏检 <= N 帧：LOST（继续预测并发布）
        int search_max_misses_ = 150;    // 漏检 > N 帧：删除航迹回到 NONE
        // New track confirmation (NONE / SEARCH -> CANDIDATE -> TRACKING). A ground blob locked at
        // 194 m scored 0.66 0.25 0.54 0.41 0.62 ..., the real target 0.70 0.72 0.68 0.60 0.70
        // (run 20261101_062614)
        int reacq_confirm_hits_ = 5;     // matches with conf >= det_init_thresh needed
        int reacq_window_ = 8;           // ... within this many frames, else the candidate is dropped
        int reacq_max_misses_ = 2;       // consecutive misses that drop the candidate
        // Time-based confirmation (> 0 replaces reacq_window / the frame count of reacq_max_misses): the same seconds at
        // 60 fps on a PC and at 5 fps on a Pi. A candidate is dropped after reacq_max_misses misses in a row AND
        // reacq_max_miss_s without a match, or when reacq_window_s have passed since it was created.
        double reacq_window_s_ = 0.0;
        double reacq_max_miss_s_ = 0.5;
        // Until the first detection has been matched once more, the miss budget is only this long: a lone flicker must
        // not keep the search on its ROI for reacq_max_miss_s (CANDIDATE does not scan the other tiles)
        double reacq_first_miss_s_ = 0.2;
        // A verified match with det_conf_thresh <= conf < det_init_thresh (inside the gate, right size) counts this much
        double reacq_weak_weight_ = 0.0;
        // 卡尔曼
        double kf_accel_pos_ = 1500.0;   // 位置过程噪声：白噪声加速度标准差，px/s^2
        // Close targets accelerate faster in the image (parallax ~ 1/range, like the size): the centre
        // process noise is max(kf_accel_pos, kf_accel_size * max(w, h)). <= 0 disables
        double kf_accel_size_ = 0.0;
        // Process noise of the size, whose state is 1/size: white acceleration std of d(1/size)/dt
        // relative to 1/size, 1/s^2. At a constant closing speed 1/size changes linearly (zero
        // acceleration); the noise covers changes of the closing speed and of the aspect
        double kf_accel_logsize_ = 8.0;
        double kf_init_lograte_std_ = 2.0; // initial std of d(ln size)/dt of a new track, 1/s
        double kf_max_lograte_ = 12.0;   // clamp of d(ln size)/dt, 1/s (size x2 in 58 ms)
        double kf_meas_px_ = 2.0;        // 观测噪声基准标准差，px（大目标、置信度 1.0 时）
        double kf_meas_small_px_ = 32.0; // 目标尺寸小于此值时观测噪声按 small/size 放大
        double kf_init_pos_std_ = 10.0;  // 新航迹位置/尺寸初始标准差，px
        double kf_init_vel_std_ = 1000.0;// 新航迹速度初始标准差，px/s（速度未知）
        double max_dt_s_ = 0.5;          // dt 上限，防止长时间无帧后预测飞出
        double stale_timeout_s_ = 0.3;   // 超过此时间无相机帧 → 不再发布旧 bbox
        // 卡尔曼速度上限，px/s。只保存目标自身的像面运动（自身旋转由 ego_motion 补偿），
        // 实测未补偿时速度发散到 -5500 px/s，预测框几帧内飞出画面
        double kf_max_vel_px_ = 1500.0;
        // The image motion of a close target scales with its size: the clamp is
        // max(kf_max_vel_px, kf_max_vel_size * max(w, h)). At 53 px the fixed 460 px/s clamp
        // held the velocity saturated and the prediction trailed by 64 px (run 20261031_151229)
        double kf_max_vel_size_ = 15.0;

        /************************3D target filter (TargetKF3D)************************/
        // Predicts the target in the image from its NED position/velocity and the own pose, so the
        // parallax of the own translation is explained (the 2D filter above only compensates rotation).
        // Both predictions are computed every frame; per track an EMA of each one's distance to the
        // matched measurement picks the one used for matching / ROI / LightTrack / LOST output.
        bool kf3d_enable_ = true;
        TargetKF3D::Params kf3d_params_;
        int kf3d_min_updates_ = 3;       // 3D prediction used only after this many updates
        double kf3d_select_ema_ = 0.3;   // EMA weight of the per-predictor measurement distance
        TargetKF3D kf3d_;
        // Second 3D filter with the Singer manoeuvre model, fed the same measurements; published on
        // /target_state (velocity + acceleration for guidance). kf3d_ (tracking, refiner) is unchanged
        bool kf3d_singer_enable_ = true;
        TargetKF3D::Params kf3d_s_params_;
        TargetKF3D kf3d_s_;
        bool kf3d_cam_ok_ = false;
        double ema2_ = -1.0, ema3_ = -1.0;   // < 0: no sample yet in this track
        void kf3d_reset() { kf3d_.reset(); kf3d_s_.reset(); ema2_ = ema3_ = -1.0; innov_hist_.clear(); kf3d_t_upd_ = -1.0; }

        /************************Motion refiner (learning/train_refiner.py)************************/
        // MLP correction of the 3D prediction from the track state and its recent innovations.
        // Off by default: enable only when its val comparison (refiner_meta.json) improves < 20 m
        bool refiner_enable_ = false;
        std::string refiner_model_;
        std::unique_ptr<MotionRefiner> refiner_;
        std::deque<MotionRefiner::Innov> innov_hist_;   // newest first, raw 3D prediction innovations
        double kf3d_t_upd_ = -1.0;                       // capture time of the last 3D update
        cv::Matx33d R_prev_own_;                         // own attitude of the previous frame
        double t_prev_own_ = -1.0;                       // < 0: none (pose missing on that frame)
        cv::Point2d refine_res_{0.0, 0.0};               // applied residual / size (log)

        /************************Target verifier (learning/train_verifier.py)************************/
        // Small CNN on a crop around a box: logit of "a drone is centred here". Checked on LightTrack
        // boxes (score 0.95+ on the background beside a close target), on YOLO recoveries outside the
        // gate and on candidate hits, for boxes of at least verifier_min_px
        bool verifier_enable_ = true;
        std::string verifier_model_;
        double verifier_thresh_ = 0.0;   // logit; set from verifier_meta.json (98% positive recall)
        int verifier_min_px_ = 12;
        std::unique_ptr<TargetVerifier> verifier_;
        float verifier_logit_ = 0.0f;    // last checked box (log); NaN-free: 0 when not checked
        int verifier_checked_ = 0;       // 0 not checked, 1 passed, 2 rejected (log)
        cv::Rect verifier_box_{-1, -1, -1, -1};   // last checked box (log)
        int sot_verifier_rejects_ = 0;   // LightTrack boxes rejected by the verifier (run total)
        bool verify(const cv::Mat& frame, const cv::Rect& box);

        /************************自身旋转补偿（ego-motion）************************/
        // 相机固连机体：机体旋转使整幅画面平移（俯仰 1 rad/s ≈ 1400 px/s）。卡尔曼匀速模型把它当成
        // 目标运动，速度估计被污染，旋转一变化预测就偏出门限。每帧按两帧之间的机体旋转把航迹中心
        // 转到新相机系：p1 = K * R_c2b^T * R_b2n(t1)^T * R_b2n(t0) * R_c2b * K^-1 * p0（忽略平移）
        bool ego_comp_ = true;
        double focal_length_ = 1397.2;   // px，与 uav_vision_png 一致
        double camera_pitch_deg_ = 0.0;  // 相机上仰安装角，与 uav_vision_png 一致
        std::string odom_topic_ = "/px4_1/fmu/out/vehicle_odometry";
        // 只补偿画面附近的航迹中心：SEARCH 中匀速预测把中心推到画面外数千 px，那里单应矩阵病态，
        // 实测平移达 10^6 px（run 20261031_124637）。画面每边外扩 ego_frame_margin × 宽/高
        double ego_frame_margin_ = 0.25;
        // 单帧补偿平移上限，px。超过即视为姿态/时间戳异常，本帧不补偿。干净运行中画面内实测最大 84 px，
        // CPU 过载（dt ~50 ms）时 585 px
        double ego_max_shift_px_ = 600.0;
        enum class EgoSkip { NONE = 0, OFF_FRAME = 1, TOO_LARGE = 2 };
        // Own pose at receive time: body->NED attitude (+ quaternion for the log), NED position and velocity
        struct AttSample { double t; cv::Matx33d R_b2n; cv::Vec4d q; cv::Vec3d p; cv::Vec3d v; };
        std::deque<AttSample> att_hist_;     // 接收时刻 + 机体→NED，约 1 s
        std::mutex att_mutex_;
        cv::Matx33d prev_R_b2n_;
        bool prev_R_ok_ = false;
        rclcpp::CallbackGroup::SharedPtr odom_group_;   // 与图像回调并行（YOLO ~30 ms 不阻塞姿态）
        rclcpp::Subscription<px4_msgs::msg::VehicleOdometry>::SharedPtr odom_sub_;
        bool att_at(double t, cv::Matx33d& R);
        // Own pose at time t: nearest sample, position extrapolated with its velocity to t
        bool pose_at(double t, AttSample& out);
        cv::Point2d ego_shift(const cv::Matx33d& R0, const cv::Matx33d& R1, double u, double v,
                              int cols, int rows) const;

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
        std::ofstream events_log_;   // detector_events.log：状态切换等事件
        std::ofstream frames_csv_;   // detector_frames.csv：每帧一行
        rclcpp::Time start_time_;
        void log_event(const std::string& text);
        void set_state(TrackState s, const std::string& reason);

        /************************YOLO************************/
        void initTensorRT();
        std::unique_ptr<YoloDetector> yolo_detector_;
        std::string yolo_model_path_;
        bool yolo_use_tensorrt_ = true;
        bool yolo_use_cuda_ = true;        ///< false: CPU only (Raspberry Pi, no GPU)
        std::string image_topic_ = "/camera/image";
        std::string yolo_trt_cache_dir_;
        std::vector<cv::Rect> search_tiles_;   // 首帧按图像尺寸生成

        /************************Detector backend************************/
        // "aerial" (AerialDetector, aerial_s_v1) or "yolo" (YoloDetector above)
        std::string detector_backend_ = "aerial";
        std::unique_ptr<AerialDetector> aerial_detector_;
        std::string aerial_model_path_;
        double aerial_conf_ = 0.3;
        double aerial_iou_ = 0.45;
        std::vector<std::string> aerial_class_names_{"drone", "bird", "helicopter", "airplane"};
        std::vector<int64_t> aerial_target_classes_{0};
        double aerial_drone_pct_min_ = 50.0;
        double aerial_uncertain_pct_min_ = 30.0;
        // all backend detections of the current frame, before the class / confidence filters, frame px;
        // for detector_dets.csv and the overlay only
        std::vector<Detection> frame_dets_;
        std::ofstream dets_csv_;     // detector_dets.csv: one row per detection
        long verdict_counts_[3] = {0, 0, 0};
        bool detector_ready() const { return yolo_detector_ || aerial_detector_; }
        // backend detection on a 640 input image, as Detection (input px, classId = model class)
        std::vector<Detection> run_detector(const cv::Mat& img) const;
        bool is_target_class(int cls) const;
        // non-target detections of the current frame (bird / helicopter / airplane), for the logs
        int n_other_ = 0;
        int other_cls_ = -1;
        float other_conf_ = 0.0f;
        std::vector<long> other_class_counts_;   // per class, whole run

        /**************************************************/
        std::thread uav_detect_result_thread_;

        void uav_detect_result_loop();
        void image_callback(const sensor_msgs::msg::Image::SharedPtr msg);

        std::vector<Detection> detect_in(const cv::Mat& frame, const cv::Rect& area, double scale = 1.0) const;
        std::vector<Detection> detect_search(const cv::Mat& frame, std::vector<cv::Rect>& areas);
        void build_search_tiles(int cols, int rows);
        cv::Rect track_roi(const cv::Rect& bounds, double scale, const cv::Point2d& centre) const;
        double roi_scale() const;
        double roi_side() const;
        void kf_set_dt(double dt);
        void kf_init(const cv::Rect& box);
        void kf_correct(const Detection& det);
        cv::Rect kf_rect(const cv::Mat& state) const;
        cv::Size2d kf_size() const;      // predicted/corrected (w, h) in px
        double kf_lograte() const;       // growth rate d(ln size)/dt of the larger axis, 1/s
        static double kf_inv(double u);  // 1/size state clamped to sizes 2..4096 px
        uint8_t published_status() const;
        static const char* state_name(TrackState s);
        static double iou(const cv::Rect& a, const cv::Rect& b);
        static double center_dist(const cv::Rect& a, const cv::Rect& b);
};
