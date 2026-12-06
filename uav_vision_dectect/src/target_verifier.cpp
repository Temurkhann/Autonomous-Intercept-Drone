#include "target_verifier.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

TargetVerifier::TargetVerifier(const std::string& model_path, int patch, double ctx, int min_side)
    : patch_(patch), ctx_(ctx), min_side_(min_side), env_(ORT_LOGGING_LEVEL_WARNING, "TargetVerifier")
{
    // ~60k parameters on a 32x32 crop: CPU, one thread, well under 1 ms (the GPU is YOLO's)
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    in_name_ = session_.GetInputNameAllocated(0, alloc).get();
    out_name_ = session_.GetOutputNameAllocated(0, alloc).get();
}

cv::Mat TargetVerifier::patch(const cv::Mat& frame, const cv::Rect& box) const
{
    const double cx = box.x + box.width / 2.0, cy = box.y + box.height / 2.0;
    // floor(v + 0.5) like rnd() in train_verifier.py (an odd box width puts the centre on .5)
    const int side = std::max(min_side_, int(std::floor(ctx_ * std::max(box.width, box.height) + 0.5)));
    const int x0 = int(std::floor(cx - side / 2.0 + 0.5));
    const int y0 = int(std::floor(cy - side / 2.0 + 0.5));
    const cv::Rect want(x0, y0, side, side);
    const cv::Rect in = want & cv::Rect(0, 0, frame.cols, frame.rows);
    if (in.area() <= 0) return cv::Mat();
    cv::Mat crop = frame(in);
    const int pl = in.x - x0, pt = in.y - y0;
    const int pr = x0 + side - (in.x + in.width), pb = y0 + side - (in.y + in.height);
    cv::Mat padded;
    if (pl || pt || pr || pb) {
        cv::copyMakeBorder(crop, padded, pt, pb, pl, pr, cv::BORDER_REPLICATE);
    } else {
        padded = crop;
    }
    cv::Mat out;
    cv::resize(padded, out, cv::Size(patch_, patch_), 0, 0, cv::INTER_LINEAR);
    return out;
}

float TargetVerifier::logit(const cv::Mat& frame, const cv::Rect& box)
{
    const cv::Mat p = patch(frame, box);
    if (p.empty()) return -1e3f;
    std::vector<float> input(3 * patch_ * patch_);
    const int n = patch_ * patch_;
    for (int y = 0; y < patch_; ++y) {
        const cv::Vec3b* row = p.ptr<cv::Vec3b>(y);
        for (int x = 0; x < patch_; ++x) {
            for (int c = 0; c < 3; ++c) input[c * n + y * patch_ + x] = row[x][c] / 255.0f;
        }
    }
    const std::array<int64_t, 4> shape{1, 3, patch_, patch_};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());
    const char* in_names[] = {in_name_.c_str()};
    const char* out_names[] = {out_name_.c_str()};
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    return out[0].GetTensorData<float>()[0];
}
