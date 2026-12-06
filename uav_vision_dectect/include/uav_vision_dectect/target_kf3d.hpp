#pragma once

#include <opencv2/core.hpp>
#include <opencv2/core/matx.hpp>

// Target position and velocity in NED, estimated from the image and the own odometry.
//
// Close in, the image motion of the target is dominated by the interceptor's own translation
// (parallax ~ own speed / range): 1800 px/s median at 5-10 m (2026-11-01 batch), which an image-plane
// constant-velocity Kalman filter with rotation-only ego compensation trailed by 100-250 px. Here the
// target moves with a constant-velocity model in the world and is projected through the current own
// pose, so own translation and rotation are explained exactly; only the target's own manoeuvre is noise.
//
// Measurement: pseudo-Cartesian point own_pos + rho * ray(u, v), rho = f * target_width / box_width,
// covariance tight across the ray (rho * pix_std / f) and loose along it (range_rel_std * rho).
// A box narrower than min_box_px gives a bearing-only update (range from the state).
// Mirrored in learning/kf3d.py (keep both in sync).
class TargetKF3D {
public:
    struct Params {
        double accel_std = 6.0;        // target acceleration (white noise), m/s^2
        double range_rel_std = 0.3;    // std of the box-width range, fraction of the range
        double init_vel_std = 10.0;    // initial velocity std, m/s
        double target_width = 0.98;    // apparent target width, m (Poligon truth, uav_vision_png)
        double min_box_px = 8.0;       // narrower boxes: bearing-only update
        double bearing_only_range_std = 1e3;
        // chi2(3 dof) 99.9%: a measurement this far off (track jumped to another object, LightTrack on
        // the background) is not fused; max_rejects in a row restart the filter from the measurement
        double nis_gate = 16.3;
        int max_rejects = 3;
        // Singer manoeuvre model (2026-11-02): acceleration is a state, a' = -a / singer_tau_s + w,
        // stationary std singer_accel_std. false = constant velocity (accel_std white noise, acceleration
        // pinned to 0): identical to the 6-state filter and to learning/kf3d.py
        bool singer = false;
        double singer_tau_s = 2.0;
        double singer_accel_std = 4.0;
        double init_acc_std = 4.0;
    };
    enum class Update { TOO_SMALL, INIT, UPDATE, REJECT, RESTART };
    struct Camera {
        double f = 599.9, cx = 960.0, cy = 540.0;
        cv::Matx33d R_c2b = cv::Matx33d::eye();
        static Camera make(double f, int cols, int rows, double pitch_deg);
        cv::Vec3d ray_ned(double u, double v, const cv::Matx33d& R_b2n) const;
        // false: behind the camera
        bool project(const cv::Vec3d& P, const cv::Vec3d& p_own, const cv::Matx33d& R_b2n,
                     cv::Point2d& uv, double& range) const;
    };

    TargetKF3D() = default;
    TargetKF3D(const Params& p, const Camera& c) : p_(p), cam_(c) {}

    void reset() { ok_ = false; n_ = 0; rejects_ = 0; }
    bool ok() const { return ok_; }
    int updates() const { return n_; }
    double time() const { return t_; }
    void predict(double t);
    Update update(double t, double u, double v, double w_px, double pix_std,
                  const cv::Vec3d& p_own, const cv::Matx33d& R_b2n);
    bool project(const cv::Vec3d& p_own, const cv::Matx33d& R_b2n, cv::Point2d& uv, double& range) const;
    cv::Vec3d pos() const { return {x_(0), x_(1), x_(2)}; }
    cv::Vec3d vel() const { return {x_(3), x_(4), x_(5)}; }
    cv::Vec3d acc() const { return {x_(6), x_(7), x_(8)}; }
    // [position, velocity, acceleration]; the acceleration block is 0 without the Singer model
    const cv::Matx<double, 9, 9>& cov() const { return P_; }
    const Camera& camera() const { return cam_; }

private:
    Params p_;
    Camera cam_;
    cv::Vec<double, 9> x_;
    cv::Matx<double, 9, 9> P_;
    double t_ = 0.0;
    bool ok_ = false;
    int n_ = 0;
    int rejects_ = 0;
};
