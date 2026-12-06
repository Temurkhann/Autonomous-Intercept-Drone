#include "motion_refiner.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

// Rotation vector (axis * angle), same formula as rotvec() in refiner_features.py
cv::Vec3d rotvec(const cv::Matx33d& R)
{
    const double c = std::clamp((R(0, 0) + R(1, 1) + R(2, 2) - 1.0) / 2.0, -1.0, 1.0);
    const double a = std::acos(c);
    if (a < 1e-9) return {0, 0, 0};
    const double s = std::sin(a);
    if (s < 1e-6) return {0, 0, 0};
    const cv::Vec3d k(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    return k * (a / (2.0 * s));
}

}  // namespace

MotionRefiner::MotionRefiner(const std::string& model_path) : env_(ORT_LOGGING_LEVEL_WARNING, "MotionRefiner")
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    session_ = Ort::Session(env_, model_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    in_name_ = session_.GetInputNameAllocated(0, alloc).get();
    out_name_ = session_.GetOutputNameAllocated(0, alloc).get();
}

std::vector<float> MotionRefiner::features(double size, double range, const cv::Vec3d& v_tgt, const cv::Vec3d& v_own,
                                           const cv::Matx33d& R_b2n, const cv::Matx33d* R_prev, double dt_frame,
                                           double t_since_update, const std::deque<Innov>& hist, double t_now,
                                           const cv::Matx33d& R_c2b)
{
    std::vector<float> f(kFeat, 0.0f);
    range = std::max(range, 0.5);
    const cv::Matx33d to_cam = R_c2b.t() * R_b2n.t();
    f[0] = float(std::log(std::max(size, 1.0)) / 5.0);
    f[1] = float(std::log(range) / 5.0);
    const cv::Vec3d vt = to_cam * v_tgt * (1.0 / range);
    const cv::Vec3d vo = to_cam * v_own * (1.0 / range);
    for (int i = 0; i < 3; ++i) {
        f[2 + i] = float(vt[i]);
        f[5 + i] = float(vo[i]);
    }
    if (R_prev && dt_frame > 1e-3) {
        const cv::Vec3d w = R_c2b.t() * rotvec(R_prev->t() * R_b2n) * (1.0 / dt_frame);
        for (int i = 0; i < 3; ++i) f[8 + i] = float(w[i]);
    }
    f[11] = float(std::clamp(t_since_update, 0.0, 1.0));
    for (int k = 0; k < kHist && k < int(hist.size()); ++k) {
        const int o = 12 + 4 * k;
        f[o] = float(std::clamp(hist[k].du, -5.0, 5.0));
        f[o + 1] = float(std::clamp(hist[k].dv, -5.0, 5.0));
        f[o + 2] = float(std::clamp(t_now - hist[k].t, 0.0, 1.0));
        f[o + 3] = 1.0f;
    }
    return f;
}

cv::Point2d MotionRefiner::residual(const std::vector<float>& feat)
{
    std::vector<float> in_data(feat);
    const std::array<int64_t, 2> shape{1, kFeat};
    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value in = Ort::Value::CreateTensor<float>(mem, in_data.data(), in_data.size(), shape.data(), shape.size());
    const char* in_names[] = {in_name_.c_str()};
    const char* out_names[] = {out_name_.c_str()};
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names, 1);
    const float* r = out[0].GetTensorData<float>();
    return {std::clamp(double(r[0]), -kOutClip, kOutClip), std::clamp(double(r[1]), -kOutClip, kOutClip)};
}
