#include "aerial_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace {

Ort::SessionOptions make_options(bool trt, bool cuda, const AerialDetectorConfig& c)
{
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
}

float iou_xyxy(const AerialDetection& a, const AerialDetection& b)
{
    const float iw = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const float ih = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;
    const float inter = iw * ih;
    const float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

// class-aware NMS, as Ultralytics' default (agnostic=False)
void nms(std::vector<AerialDetection>& dets, float thr)
{
    std::sort(dets.begin(), dets.end(),
              [](const AerialDetection& a, const AerialDetection& b) { return a.confidence > b.confidence; });
    std::vector<AerialDetection> keep;
    std::vector<bool> dead(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (dead[i]) continue;
        keep.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j)
            if (!dead[j] && dets[j].class_id == dets[i].class_id && iou_xyxy(dets[i], dets[j]) > thr) dead[j] = true;
    }
    dets = std::move(keep);
}

}  // namespace

AerialDetector::AerialDetector(const AerialDetectorConfig& config)
    : config_(config), env_(ORT_LOGGING_LEVEL_WARNING, "AerialDetector")
{
    struct Try { bool trt, cuda; const char* name; };
    std::vector<Try> tries;
    if (config.useTensorRT && !config.trtCacheDir.empty()) tries.push_back({true, true, "TensorRT"});
    if (config.useCUDA) tries.push_back({false, true, "CUDA"});
    tries.push_back({false, false, "CPU"});
    for (size_t i = 0; i < tries.size(); ++i) {
        try {
            session_ = Ort::Session(env_, config.modelPath.c_str(), make_options(tries[i].trt, tries[i].cuda, config));
            provider_ = tries[i].name;
            break;
        } catch (const Ort::Exception& e) {
            if (i + 1 == tries.size()) throw;
            std::cerr << "AerialDetector: " << tries[i].name << " provider unavailable (" << e.what()
                      << "), trying " << tries[i + 1].name << std::endl;
        }
    }

    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_.GetInputNameAllocated(0, alloc).get();
    output_name_ = session_.GetOutputNameAllocated(0, alloc).get();

    const auto in_shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    in_w_ = in_h_ = config.imgsz;
    if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
        in_h_ = int(in_shape[2]);
        in_w_ = int(in_shape[3]);
    }
    const auto out_shape = session_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    std::ostringstream os;
    for (size_t i = 0; i < out_shape.size(); ++i) os << (i ? "x" : "") << out_shape[i];
    out_shape_str_ = os.str();
    // [1, N, 6]: end-to-end (YOLO26 one-to-one head, no NMS); [1, 4 + nc, A]: raw, needs NMS
    if (out_shape.size() != 3)
        throw std::runtime_error("AerialDetector: unexpected output shape " + out_shape_str_);
    if (out_shape[2] == 6) {
        end2end_ = true;
    } else if (out_shape[1] > 4 && out_shape[1] < out_shape[2]) {
        end2end_ = false;
    } else {
        throw std::runtime_error("AerialDetector: unexpected output shape " + out_shape_str_);
    }
    input_.resize(size_t(3) * in_w_ * in_h_);
}

// Ultralytics LetterBox(auto=False, center=True): r = min(H/h, W/w), resize to round(w*r) x round(h*r),
// pad (dw, dh) split as round(d - 0.1) / round(d + 0.1), fill 114
void AerialDetector::preprocess(const cv::Mat& img, float& gain, float& pad_x, float& pad_y)
{
    gain = std::min(float(in_h_) / img.rows, float(in_w_) / img.cols);
    const int new_w = int(std::lround(img.cols * gain));
    const int new_h = int(std::lround(img.rows * gain));
    const float dw = (in_w_ - new_w) / 2.0f, dh = (in_h_ - new_h) / 2.0f;
    const int left = int(std::lround(dw - 0.1f)), top = int(std::lround(dh - 0.1f));
    pad_x = float(left);
    pad_y = float(top);

    canvas_.create(in_h_, in_w_, CV_8UC3);
    canvas_.setTo(cv::Scalar(114, 114, 114));
    cv::Mat dst = canvas_(cv::Rect(left, top, new_w, new_h));
    if (new_w == img.cols && new_h == img.rows) img.copyTo(dst);
    else cv::resize(img, dst, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    // BGR HWC uint8 -> RGB CHW float [0, 1]
    const int plane = in_w_ * in_h_;
    float* r = input_.data();
    float* g = r + plane;
    float* b = g + plane;
    for (int y = 0; y < in_h_; ++y) {
        const uint8_t* p = canvas_.ptr<uint8_t>(y);
        const int o = y * in_w_;
        for (int x = 0; x < in_w_; ++x, p += 3) {
            b[o + x] = p[0] * (1.0f / 255.0f);
            g[o + x] = p[1] * (1.0f / 255.0f);
            r[o + x] = p[2] * (1.0f / 255.0f);
        }
    }
}

std::vector<AerialDetection> AerialDetector::detect(const cv::Mat& img)
{
    std::vector<AerialDetection> dets;
    if (img.empty()) return dets;
    float gain, pad_x, pad_y;
    preprocess(img, gain, pad_x, pad_y);

    const std::array<int64_t, 4> shape = {1, 3, in_h_, in_w_};
    const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, input_.data(), input_.size(), shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outs = session_.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    const auto os = outs[0].GetTensorTypeAndShapeInfo().GetShape();
    const float* out = outs[0].GetTensorData<float>();

    const float W = float(img.cols), H = float(img.rows);
    // input px -> frame px (Ultralytics scale_boxes), clipped to the frame
    auto add = [&](float x1, float y1, float x2, float y2, float score, int cls) -> AerialDetection* {
        AerialDetection d;
        d.class_id = cls;
        d.class_name = cls >= 0 && cls < int(config_.classNames.size()) ? config_.classNames[cls]
                                                                       : std::to_string(cls);
        d.confidence = score;
        d.x1 = std::clamp((x1 - pad_x) / gain, 0.0f, W);
        d.y1 = std::clamp((y1 - pad_y) / gain, 0.0f, H);
        d.x2 = std::clamp((x2 - pad_x) / gain, 0.0f, W);
        d.y2 = std::clamp((y2 - pad_y) / gain, 0.0f, H);
        if (!(d.x2 > d.x1 && d.y2 > d.y1)) return nullptr;
        dets.push_back(std::move(d));
        return &dets.back();
    };

    if (end2end_) {
        // [1, N, 6] carries the winning class score only: drone_pct is known when the box is a drone,
        // otherwise unknown (-1); top_other is known only for a non-drone box
        const int n = int(os[1]);
        for (int i = 0; i < n; ++i) {
            const float* r = out + i * 6;
            if (r[4] < config_.conf) continue;
            AerialDetection* d = add(r[0], r[1], r[2], r[3], r[4], int(std::lround(r[5])));
            if (!d) continue;
            d->drone_pct = d->class_id == 0 ? 100.0f * r[4] : -1.0f;
            d->top_other_class = d->class_id == 0 ? -1 : d->class_id;
            d->top_other_pct = d->class_id == 0 ? -1.0f : 100.0f * r[4];
            d->verdict = d->class_id == 0 ? drone_verdict(d->drone_pct, config_.dronePctMin, config_.uncertainPctMin)
                                          : DroneVerdict::NOT_DRONE;
        }
        return dets;
    }

    // raw [1, 4 + nc, A], channel-major: cx, cy, w, h, class scores (sigmoid, independent)
    const int rows = int(os[1]), A = int(os[2]);
    for (int i = 0; i < A; ++i) {
        float best = 0.0f;
        int cls = 0;
        for (int c = 4; c < rows; ++c) {
            const float s = out[c * A + i];
            if (s > best) { best = s; cls = c - 4; }
        }
        if (best < config_.conf) continue;
        const float cx = out[i], cy = out[A + i], w = out[2 * A + i], h = out[3 * A + i];
        AerialDetection* d = add(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, cls);
        if (!d) continue;
        // scores of this anchor: they travel with the box through NMS (no re-association needed)
        d->drone_pct = 100.0f * out[4 * A + i];
        for (int c = 5; c < rows; ++c) {
            const float s = 100.0f * out[c * A + i];
            if (d->top_other_class < 0 || s > d->top_other_pct) { d->top_other_pct = s; d->top_other_class = c - 4; }
        }
        d->verdict = drone_verdict(d->drone_pct, config_.dronePctMin, config_.uncertainPctMin);
    }
    nms(dets, config_.iou);
    return dets;
}

DroneVerdict drone_verdict(float drone_pct, float drone_min, float uncertain_min)
{
    if (drone_pct >= drone_min) return DroneVerdict::DRONE;
    if (drone_pct >= uncertain_min) return DroneVerdict::UNCERTAIN;
    return DroneVerdict::NOT_DRONE;
}

const char* verdict_name(DroneVerdict v)
{
    switch (v) {
    case DroneVerdict::DRONE: return "DRONE";
    case DroneVerdict::UNCERTAIN: return "NOANIQ";
    case DroneVerdict::NOT_DRONE: return "DRONE EMAS";
    }
    return "?";
}
