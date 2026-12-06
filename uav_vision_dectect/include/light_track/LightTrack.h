#ifndef LIGHTTRACK_LIGHTTRACK_H
#define LIGHTTRACK_LIGHTTRACK_H

#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

using namespace cv;

typedef struct Bbox {
    float x0;
    float y0;
    float x1;
    float y1;
} Bbox;

class LightTrack {
public:
    LightTrack(const char *model_init, const char *model_update, bool use_cuda = true);
    ~LightTrack() = default;

    void init(const uint8_t *img, Bbox &box, int im_h, int im_w);
    void track(const uint8_t *img);

    // Runs init + track on a synthetic frame so the CUDA provider's lazy setup (cuDNN algo search,
    // kernel load) happens at startup. Returns the duration of each update call, ms.
    std::vector<double> warmup(int iterations = 3);

    int cls_score_position = 0;   // 本帧实际选中的响应格（加窗惩罚后的峰值，与 bbox 解码同一格）
    float track_score = 0.0f;
    bool target_pos_change(void);
    float max_peak_jump = 5.0f;   // 相邻帧响应峰值最大允许格距（18x18 响应图）
    float last_peak_jump = 0.0f;  // 最近一次峰值格距（日志用）

    cv::Point target_pos = {0, 0};
    cv::Point2f target_sz = {0.f, 0.f};

private:
    // 上一帧响应峰值位置（170 ≈ 18x18 响应图中心）。按实例保存，多个跟踪器互不干扰
    static constexpr int kCenterPeakPosition = 170;
    int last_cls_score_position = kCenterPeakPosition;

    Ort::Env env_;
    Ort::Session session_init_;
    Ort::Session session_update_;

    std::vector<float> zf_;
    static constexpr int ZF_CHANNELS = 96;
    static constexpr int ZF_SIZE = 8;

    static constexpr float mean_vals[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float std_vals[3]  = {0.229f, 0.224f, 0.225f};

    int stride = 16;
    int even = 0;
    int exemplar_size = 127;
    int instance_size = 288;
    float lr = 0.616f;
    float ratio = 1;
    float penalty_tk = 0.007f;
    float context_amount = 0.5f;
    float window_influence = 0.225f;
    int score_size;
    int total_stride = 16;

    int ori_img_w = 960;
    int ori_img_h = 640;

    void grids();
    cv::Mat get_subwindow_tracking(cv::Mat im, cv::Point2f pos, int model_sz, int original_sz);
    void update(const cv::Mat &x_crops, float scale_z);
    std::vector<float> preprocess(const cv::Mat& img);

    std::vector<float> window;
    std::vector<float> grid_to_search_x;
    std::vector<float> grid_to_search_y;
};

#endif //LIGHTTRACK_LIGHTTRACK_H
