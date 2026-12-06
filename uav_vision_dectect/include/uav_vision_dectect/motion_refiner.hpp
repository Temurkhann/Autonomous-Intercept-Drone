#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/core/matx.hpp>

#include <deque>
#include <string>
#include <vector>

// Learned correction of the TargetKF3D image prediction (learning/train_refiner.py): a small MLP maps
// the track state and the recent 3D innovations to residual = (true centre - pred3) / size.
// The features mirror learning/refiner_features.py exactly (keep both in sync).
class MotionRefiner {
public:
    static constexpr int kHist = 5;
    static constexpr int kFeat = 12 + 4 * kHist;
    static constexpr double kOutClip = 2.0;

    struct Innov { double du, dv, t; };   // (measurement - pred3) / size at update time t

    explicit MotionRefiner(const std::string& model_path);

    static std::vector<float> features(double size, double range, const cv::Vec3d& v_tgt, const cv::Vec3d& v_own,
                                       const cv::Matx33d& R_b2n, const cv::Matx33d* R_prev, double dt_frame,
                                       double t_since_update, const std::deque<Innov>& hist, double t_now,
                                       const cv::Matx33d& R_c2b);
    // residual / size, clipped to +-kOutClip
    cv::Point2d residual(const std::vector<float>& feat);

private:
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string in_name_, out_name_;
};
