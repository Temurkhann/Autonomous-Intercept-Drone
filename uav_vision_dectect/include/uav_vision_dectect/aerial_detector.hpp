#pragma once

// AerialDetector: Ultralytics YOLO26s aerial model (aerial_s_v1: drone / bird / helicopter / airplane)
// on ONNX Runtime. C++ twin of aerial/aerial_detector.py: same preprocessing as Ultralytics
// (letterbox with 114 fill, BGR->RGB, /255, NCHW float32), boxes in original frame pixels.
// Exported by aerial/export_onnx.py.

#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <onnxruntime_cxx_api.h>

// Verdict on "is this box a drone", from the drone class score alone (label / log only, the tracker
// does not read it). Class scores are independent sigmoids: "not a drone" is NOT 100 - drone_pct.
enum class DroneVerdict : int { DRONE = 0, UNCERTAIN = 1, NOT_DRONE = 2 };
const char* verdict_name(DroneVerdict v);   // "DRONE" / "NOANIQ" / "DRONE EMAS"

struct AerialDetection {
    int class_id = 0;
    std::string class_name;
    float confidence = 0.0f;
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;   // original frame pixels
    // Scores of this box's own anchor (after NMS), x 100. drone_pct: class 0; top_other: best of the rest
    float drone_pct = 0.0f;
    int top_other_class = -1;
    float top_other_pct = 0.0f;
    DroneVerdict verdict = DroneVerdict::NOT_DRONE;
};

// drone_pct >= drone_min: DRONE; >= uncertain_min: NOANIQ; else DRONE EMAS
DroneVerdict drone_verdict(float drone_pct, float drone_min, float uncertain_min);

struct AerialDetectorConfig {
    std::string modelPath;
    int imgsz = 640;                // overridden by a static model input
    float conf = 0.3f;
    float iou = 0.45f;              // NMS, only for a raw [1, 4 + nc, A] output
    std::vector<std::string> classNames;
    float dronePctMin = 50.0f;       // verdict DRONE at drone_pct >= this (aerial_drone_pct_min)
    float uncertainPctMin = 30.0f;   // verdict NOANIQ between this and dronePctMin (aerial_uncertain_pct_min)
    // TensorRT FP16 -> CUDA -> CPU, as YoloDetector. Engine cached in trtCacheDir (empty: no TensorRT)
    bool useTensorRT = true;
    bool useCUDA = true;            // false (and no TensorRT): CPU only
    bool trtFp16 = true;
    std::string trtCacheDir;
};

class AerialDetector {
public:
    explicit AerialDetector(const AerialDetectorConfig& config);
    AerialDetector(const AerialDetector&) = delete;
    AerialDetector& operator=(const AerialDetector&) = delete;

    // img: BGR uint8 (OpenCV)
    std::vector<AerialDetection> detect(const cv::Mat& img);

    const std::string& provider() const { return provider_; }
    int input_width() const { return in_w_; }
    int input_height() const { return in_h_; }
    bool end2end() const { return end2end_; }
    // "1x300x6" etc., for the startup log
    const std::string& output_shape() const { return out_shape_str_; }

private:
    void preprocess(const cv::Mat& img, float& gain, float& pad_x, float& pad_y);

    AerialDetectorConfig config_;
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string input_name_, output_name_;
    std::string provider_ = "CPU";
    int in_w_ = 640, in_h_ = 640;
    bool end2end_ = true;           // [1, N, 6] = x1, y1, x2, y2, score, class
    std::string out_shape_str_;
    std::vector<float> input_;      // reused NCHW buffer
    cv::Mat canvas_;                // reused letterbox canvas
};
