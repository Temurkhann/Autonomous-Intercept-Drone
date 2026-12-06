// aerial_detect_cli: run the C++ AerialDetector on image files, one JSON line per image.
// Offline check of the exported model on image files.
//
//   aerial_detect_cli MODEL.onnx {trt|cuda|cpu} CONF IMAGE...
//   -> {"image": "...", "w": 1920, "h": 1080, "ms": 4.1,
//       "dets": [[cls, conf, x1, y1, x2, y2, drone_pct, top_other_class, top_other_pct, "verdict"], ...]}
// verdict thresholds: AerialDetectorConfig defaults (50 / 30, as config/params.yaml)
// The first line on stderr names the provider actually used (falls back TRT -> CUDA -> CPU).

#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <string>

#include <opencv2/imgcodecs.hpp>

#include "aerial_detector.hpp"

int main(int argc, char** argv)
{
    if (argc < 5) {
        std::cerr << "usage: " << argv[0] << " MODEL.onnx {trt|cuda|cpu} CONF IMAGE..." << std::endl;
        return 2;
    }
    const std::string prov = argv[2];
    AerialDetectorConfig c;
    c.modelPath = argv[1];
    c.conf = std::strtof(argv[3], nullptr);
    c.classNames = {"drone", "bird", "helicopter", "airplane"};
    c.useTensorRT = prov == "trt";
    c.useCUDA = prov != "cpu";
    if (c.useTensorRT) {
        const char* home = std::getenv("HOME");
        c.trtCacheDir = std::string(home ? home : "/tmp") + "/.cache/uav_vision_dectect/trt";
    }
    AerialDetector det(c);
    std::cerr << "provider " << det.provider() << " input " << det.input_width() << "x" << det.input_height()
              << " output " << det.output_shape() << std::endl;

    cv::Mat warm(det.input_height(), det.input_width(), CV_8UC3, cv::Scalar(114, 114, 114));
    for (int i = 0; i < 3; ++i) det.detect(warm);

    for (int i = 4; i < argc; ++i) {
        const cv::Mat img = cv::imread(argv[i], cv::IMREAD_COLOR);
        if (img.empty()) {
            std::cerr << "unreadable: " << argv[i] << std::endl;
            continue;
        }
        const int64 t = cv::getTickCount();
        const auto dets = det.detect(img);
        const double ms = (cv::getTickCount() - t) * 1000.0 / cv::getTickFrequency();
        std::printf("{\"image\": \"%s\", \"w\": %d, \"h\": %d, \"ms\": %.3f, \"dets\": [", argv[i], img.cols, img.rows, ms);
        for (size_t k = 0; k < dets.size(); ++k) {
            const auto& d = dets[k];
            std::printf("%s[%d, %.5f, %.2f, %.2f, %.2f, %.2f, %.3f, %d, %.3f, \"%s\"]", k ? ", " : "", d.class_id,
                        d.confidence, d.x1, d.y1, d.x2, d.y2, d.drone_pct, d.top_other_class, d.top_other_pct,
                        verdict_name(d.verdict));
        }
        std::printf("]}\n");
    }
    return 0;
}
