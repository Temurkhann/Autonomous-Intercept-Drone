#include "yolo_detector.hpp"

#include <iostream>
#include <algorithm>
#include <memory>
#include <vector>

YoloDetector::YoloDetector(const DetectorConfig& config)
    : config_(config)
    , env_(ORT_LOGGING_LEVEL_WARNING, "YoloDetector")
    , session_(nullptr)
{
    // Providers are tried in order TensorRT -> CUDA -> CPU. A provider whose libraries are missing
    // throws either when appended or when the session is created, so the session is built per try.
    auto make_opts = [](bool trt, bool cuda, const DetectorConfig& c) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (trt) {
            const OrtApi& api = Ort::GetApi();
            OrtTensorRTProviderOptionsV2* t = nullptr;
            Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&t));
            std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)>
                guard(t, api.ReleaseTensorRTProviderOptions);
            const std::string fp16 = c.trtFp16 ? "1" : "0";
            std::vector<const char*> keys = {"device_id", "trt_fp16_enable", "trt_engine_cache_enable",
                                             "trt_engine_cache_path", "trt_timing_cache_enable",
                                             "trt_timing_cache_path"};
            std::vector<const char*> vals = {"0", fp16.c_str(), "1", c.trtCacheDir.c_str(), "1",
                                             c.trtCacheDir.c_str()};
            Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(t, keys.data(), vals.data(), keys.size()));
            opts.AppendExecutionProvider_TensorRT_V2(*t);
        }
        if (cuda) {
            OrtCUDAProviderOptions cuda_opts;
            cuda_opts.device_id = 0;
            opts.AppendExecutionProvider_CUDA(cuda_opts);
        }
        return opts;
    };

    struct Try { bool trt, cuda; const char* name; };
    std::vector<Try> tries;
    if (config.useTensorRT && !config.trtCacheDir.empty()) tries.push_back({true, true, "TensorRT"});
    tries.push_back({false, true, "CUDA"});
    tries.push_back({false, false, "CPU"});
    for (size_t i = 0; i < tries.size(); ++i) {
        try {
            Ort::SessionOptions opts = make_opts(tries[i].trt, tries[i].cuda, config);
            session_ = Ort::Session(env_, config.modelPath.c_str(), opts);
            provider_ = tries[i].name;
            break;
        } catch (const Ort::Exception& e) {
            if (i + 1 == tries.size()) throw;
            std::cerr << "YoloDetector: " << tries[i].name << " provider unavailable (" << e.what()
                      << "), trying " << tries[i + 1].name << std::endl;
        }
    }

    auto input_name = session_.GetInputNameAllocated(0, allocator_);
    input_name_ = input_name.get();

    auto output_name = session_.GetOutputNameAllocated(0, allocator_);
    output_name_ = output_name.get();

    // Static input size of the model wins over the config (YOLO11 exports are fixed-size)
    auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
        config_.inputHeight = static_cast<int>(in_shape[2]);
        config_.inputWidth = static_cast<int>(in_shape[3]);
    }
    // [1, A, D] with A >> D is YOLOv5 (one row per anchor); [1, D, A] is YOLOv8/YOLO11
    auto out_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (out_shape.size() == 3 && out_shape[1] > 0 && out_shape[2] > 0 && out_shape[1] < out_shape[2])
        format_ = YoloFormat::YOLOV8;

    std::cout << "ONNX model loaded: " << config.modelPath << " (provider " << provider_ << ", format "
              << (format_ == YoloFormat::YOLOV8 ? "YOLOv8/11" : "YOLOv5") << ")" << std::endl;
    std::cout << "  Input:  " << input_name_ << " [1, 3, " << config_.inputHeight << ", " << config_.inputWidth << "]" << std::endl;
    std::cout << "  Output: " << output_name_ << std::endl;
}

cv::Mat YoloDetector::letterbox(const cv::Mat& img, float& ratio, int& pad_x, int& pad_y) {
    float r_w = (float)config_.inputWidth / img.cols;
    float r_h = (float)config_.inputHeight / img.rows;
    ratio = std::min(r_w, r_h);

    int new_w = static_cast<int>(img.cols * ratio);
    int new_h = static_cast<int>(img.rows * ratio);
    pad_x = (config_.inputWidth - new_w) / 2;
    pad_y = (config_.inputHeight - new_h) / 2;

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat out(config_.inputHeight, config_.inputWidth, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_x, pad_y, new_w, new_h)));
    return out;
}

float YoloDetector::iou(const Detection& a, const Detection& b) {
    int x1 = std::max(a.box.x, b.box.x);
    int y1 = std::max(a.box.y, b.box.y);
    int x2 = std::min(a.box.x + a.box.width, b.box.x + b.box.width);
    int y2 = std::min(a.box.y + a.box.height, b.box.y + b.box.height);

    if (x1 >= x2 || y1 >= y2) return 0.0f;

    float inter_area = (x2 - x1) * (y2 - y1);
    float union_area = a.box.area() + b.box.area() - inter_area;
    return inter_area / union_area;
}

void YoloDetector::nms(std::vector<Detection>& dets, float nms_thresh) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.conf > b.conf;
    });

    std::vector<Detection> result;
    std::vector<bool> suppressed(dets.size(), false);

    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        result.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!suppressed[j] && dets[i].classId == dets[j].classId &&
                iou(dets[i], dets[j]) > nms_thresh) {
                suppressed[j] = true;
            }
        }
    }
    dets = std::move(result);
}

std::vector<Detection> YoloDetector::detect(const cv::Mat& img_raw) {
    // Letterbox preprocessing
    float ratio;
    int pad_x, pad_y;
    cv::Mat input_img = letterbox(img_raw, ratio, pad_x, pad_y);

    // BGR -> RGB, HWC -> CHW, normalize to [0, 1]
    cv::Mat rgb;
    cv::cvtColor(input_img, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0f / 255.0f);

    std::vector<float> input_data(3 * config_.inputHeight * config_.inputWidth);
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);
    for (int c = 0; c < 3; ++c) {
        memcpy(input_data.data() + c * config_.inputHeight * config_.inputWidth,
               channels[c].data, config_.inputHeight * config_.inputWidth * sizeof(float));
    }

    // Run inference
    std::array<int64_t, 4> input_shape = {1, 3, config_.inputHeight, config_.inputWidth};
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_data.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    auto output_tensors = session_.Run(Ort::RunOptions{nullptr},
        input_names, &input_tensor, 1, output_names, 1);

    auto& out_tensor = output_tensors[0];
    auto out_shape = out_tensor.GetTensorTypeAndShapeInfo().GetShape();
    const float* out_data = out_tensor.GetTensorData<float>();
    std::vector<Detection> detections;

    auto push = [&](float bx, float by, float bw, float bh, float score, int class_id) {
        // Map from letterbox coords back to original image coords
        const float cx = (bx - pad_x) / ratio;
        const float cy = (by - pad_y) / ratio;
        const float w = bw / ratio;
        const float h = bh / ratio;
        Detection det;
        det.box = cv::Rect(int(cx - w/2), int(cy - h/2), int(w), int(h));
        det.conf = score;
        det.classId = class_id;
        detections.push_back(det);
    };

    if (format_ == YoloFormat::YOLOV8) {
        // [1, 4 + nc, A], channel-major: value k of anchor i is at k * A + i
        const int rows = static_cast<int>(out_shape[1]);
        const int A = static_cast<int>(out_shape[2]);
        for (int i = 0; i < A; ++i) {
            float score = 0.0f;
            int class_id = 0;
            for (int c = 4; c < rows; ++c) {
                const float s = out_data[c * A + i];
                if (s > score) { score = s; class_id = c - 4; }
            }
            if (score < config_.confThreshold) continue;
            push(out_data[i], out_data[A + i], out_data[2 * A + i], out_data[3 * A + i], score, class_id);
        }
        nms(detections, config_.iouThreshold);
        return detections;
    }

    // YOLOv5 [1, num_anchors, data_len]: cx, cy, w, h, obj_conf, cls_scores...
    int num_anchors = static_cast<int>(out_shape[1]);
    int data_len = static_cast<int>(out_shape[2]);

    for (int i = 0; i < num_anchors; ++i) {
        const float* row = out_data + i * data_len;
        float obj_conf = row[4];

        if (obj_conf < config_.confThreshold) continue;

        float max_cls_score = 0;
        int class_id = 0;
        if (data_len > 5) {
            for (int c = 5; c < data_len; ++c) {
                if (row[c] > max_cls_score) {
                    max_cls_score = row[c];
                    class_id = c - 5;
                }
            }
        } else {
            max_cls_score = 1.0f;
        }

        float score = obj_conf * max_cls_score;
        if (score < config_.confThreshold) continue;
        push(row[0], row[1], row[2], row[3], score, class_id);
    }

    nms(detections, config_.iouThreshold);
    return detections;
}

void YoloDetector::draw(cv::Mat& img, const std::vector<Detection>& objects) {
    for (const auto& obj : objects) {
        cv::rectangle(img, obj.box, cv::Scalar(255, 0, 0), 2);
        std::string label = cv::format("%.2f", obj.conf);
        cv::putText(img, label, cv::Point(obj.box.x, obj.box.y - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 0, 0), 2);
    }
}