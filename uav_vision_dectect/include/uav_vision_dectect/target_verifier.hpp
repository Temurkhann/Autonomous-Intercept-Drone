#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <string>

// Small CNN (learning/train_verifier.py): is a drone centred in this box?
// LightTrack keeps a score of 0.95+ after sliding off a close, fast target onto the background beside
// it, so its own score cannot reject that box; the verifier looks at the box content instead.
// Input crop: centred on the box, side max(min_side, ctx * max(w, h)), border replicated, resized
// (INTER_LINEAR) to patch x patch, BGR / 255, NCHW. Must match cut_patch() in train_verifier.py.
class TargetVerifier {
public:
    TargetVerifier(const std::string& model_path, int patch = 32, double ctx = 2.0, int min_side = 16);

    // Logit of "target centred in box" (> threshold: accept)
    float logit(const cv::Mat& frame, const cv::Rect& box);

    // Crop used by logit(), PATCH x PATCH BGR8 (for tests / debugging)
    cv::Mat patch(const cv::Mat& frame, const cv::Rect& box) const;

private:
    int patch_;
    double ctx_;
    int min_side_;
    Ort::Env env_;
    Ort::Session session_{nullptr};
    std::string in_name_, out_name_;
};
