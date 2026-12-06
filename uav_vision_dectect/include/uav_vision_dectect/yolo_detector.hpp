#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

// 检测结果结构体
struct Detection {
    cv::Rect box;
    float conf;
    int classId;
    // aerial backend only (AerialDetection scores x 100, verdict 0 DRONE / 1 NOANIQ / 2 DRONE EMAS);
    // -1 = not available (YOLO backend, LightTrack box). Logged and drawn, never read by the tracker
    float drone_pct = -1.0f;
    int top_other_class = -1;
    float top_other_pct = -1.0f;
    int verdict = -1;
};

// 检测器配置参数
struct DetectorConfig {
    float confThreshold = 0.4f;
    float iouThreshold = 0.45f;
    std::string modelPath;
    int inputWidth = 640;
    int inputHeight = 640;
    // TensorRT provider (FP16): engine is built on the first run (~1-3 min) and cached in
    // trtCacheDir; falls back to CUDA, then CPU, when TensorRT is not available
    bool useTensorRT = true;
    bool trtFp16 = true;
    std::string trtCacheDir;
};

// Output layout, detected from the output shape when the model is loaded
//   YOLOV5: [1, anchors, 5 + nc]  cx, cy, w, h, obj, cls...   (score = obj * cls)
//   YOLOV8: [1, 4 + nc, anchors]  cx, cy, w, h, cls...        (YOLOv8 / YOLO11, no objectness)
enum class YoloFormat { YOLOV5, YOLOV8 };

class YoloDetector {
public:
    // 构造函数
    explicit YoloDetector(const DetectorConfig& config);

    // 析构函数
    ~YoloDetector() = default;

    // 禁止拷贝，只允许移动
    YoloDetector(const YoloDetector&) = delete;
    YoloDetector& operator=(const YoloDetector&) = delete;

    // 核心检测函数：输入图片，返回检测结果列表
    std::vector<Detection> detect(const cv::Mat& img);

    // 静态辅助函数：将检测结果绘制到图片上
    static void draw(cv::Mat& img, const std::vector<Detection>& objects);

private:
    cv::Mat letterbox(const cv::Mat& img, float& ratio, int& pad_x, int& pad_y);
    void nms(std::vector<Detection>& dets, float nms_thresh);
    static float iou(const Detection& a, const Detection& b);

    // 成员变量
    DetectorConfig config_;
    Ort::Env env_;
    Ort::Session session_;
    Ort::AllocatorWithDefaultOptions allocator_;

    std::string input_name_;
    std::string output_name_;
    YoloFormat format_ = YoloFormat::YOLOV5;

public:
    YoloFormat format() const { return format_; }
    const std::string& provider() const { return provider_; }

private:
    std::string provider_ = "CPU";
};