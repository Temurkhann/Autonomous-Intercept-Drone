#include "target_kf3d.hpp"

#include <algorithm>
#include <cmath>

TargetKF3D::Camera TargetKF3D::Camera::make(double f, int cols, int rows, double pitch_deg)
{
    Camera c;
    c.f = f;
    c.cx = cols / 2.0;
    c.cy = rows / 2.0;
    // camera x -> body y, camera y -> body z, camera z -> body x, tilted up (UavTopicSubscrib::ego_shift)
    const double p = pitch_deg * M_PI / 180.0;
    c.R_c2b = cv::Matx33d(0, std::sin(p), std::cos(p),
                          1, 0, 0,
                          0, std::cos(p), -std::sin(p));
    return c;
}

cv::Vec3d TargetKF3D::Camera::ray_ned(double u, double v, const cv::Matx33d& R_b2n) const
{
    const cv::Vec3d d = R_b2n * (R_c2b * cv::Vec3d((u - cx) / f, (v - cy) / f, 1.0));
    return d / cv::norm(d);
}

bool TargetKF3D::Camera::project(const cv::Vec3d& P, const cv::Vec3d& p_own, const cv::Matx33d& R_b2n,
                                 cv::Point2d& uv, double& range) const
{
    const cv::Vec3d c = R_c2b.t() * (R_b2n.t() * (P - p_own));
    if (c[2] < 0.1) return false;
    uv = {f * c[0] / c[2] + cx, f * c[1] / c[2] + cy};
    range = cv::norm(c);
    return true;
}

void TargetKF3D::predict(double t)
{
    if (!ok_) return;
    const double dt = std::min(std::max(t - t_, 0.0), 0.5);
    if (dt <= 0.0) return;
    cv::Matx<double, 9, 9> F = cv::Matx<double, 9, 9>::eye();
    cv::Matx<double, 9, 9> Q = cv::Matx<double, 9, 9>::zeros();
    const double T = dt, T2 = T * T, T3 = T2 * T, T4 = T3 * T, T5 = T4 * T;
    if (!p_.singer) {
        // constant velocity, white-noise acceleration; acceleration state stays 0 (F_aa = 1, P_aa = 0, Q_aa = 0)
        const double q = p_.accel_std * p_.accel_std;
        for (int i = 0; i < 3; ++i) {
            F(i, i + 3) = T;
            Q(i, i) = q * T4 / 4.0;
            Q(i, i + 3) = Q(i + 3, i) = q * T3 / 2.0;
            Q(i + 3, i + 3) = q * T2;
        }
    } else {
        // Singer: exact transition, Q for alpha * T << 1 (frame dt ~17 ms, alpha ~0.5 1/s)
        const double a = 1.0 / std::max(p_.singer_tau_s, 1e-3);
        const double e = std::exp(-a * T);
        const double qc = 2.0 * a * p_.singer_accel_std * p_.singer_accel_std;
        for (int i = 0; i < 3; ++i) {
            F(i, i + 3) = T;
            F(i, i + 6) = (a * T - 1.0 + e) / (a * a);
            F(i + 3, i + 6) = (1.0 - e) / a;
            F(i + 6, i + 6) = e;
            Q(i, i) = qc * T5 / 20.0;
            Q(i, i + 3) = Q(i + 3, i) = qc * T4 / 8.0;
            Q(i, i + 6) = Q(i + 6, i) = qc * T3 / 6.0;
            Q(i + 3, i + 3) = qc * T3 / 3.0;
            Q(i + 3, i + 6) = Q(i + 6, i + 3) = qc * T2 / 2.0;
            Q(i + 6, i + 6) = qc * T;
        }
    }
    x_ = F * x_;
    P_ = F * P_ * F.t() + Q;
    t_ = t;
}

TargetKF3D::Update TargetKF3D::update(double t, double u, double v, double w_px, double pix_std,
                                      const cv::Vec3d& p_own, const cv::Matx33d& R_b2n)
{
    const cv::Vec3d d = cam_.ray_ned(u, v, R_b2n);
    double rho, sr;
    if (w_px >= p_.min_box_px) {
        rho = cam_.f * p_.target_width / std::max(w_px, 1.0);
        sr = p_.range_rel_std * rho;
    } else if (ok_) {
        rho = std::max(1.0, (pos() - p_own).dot(d));    // bearing only: range from the state
        sr = p_.bearing_only_range_std;
    } else {
        return Update::TOO_SMALL;
    }
    const cv::Vec3d z = p_own + rho * d;
    const double st = rho * pix_std / cam_.f;
    const cv::Matx33d D = d * d.t();
    const cv::Matx33d R = st * st * (cv::Matx33d::eye() - D) + sr * sr * D;

    if (!ok_) {
        x_ = cv::Vec<double, 9>::all(0.0);
        for (int i = 0; i < 3; ++i) x_(i) = z[i];
        P_ = cv::Matx<double, 9, 9>::zeros();
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) P_(i, j) = R(i, j);
            P_(i + 3, i + 3) = p_.init_vel_std * p_.init_vel_std;
            if (p_.singer) P_(i + 6, i + 6) = p_.init_acc_std * p_.init_acc_std;
        }
        t_ = t;
        ok_ = true;
        n_ = 1;
        rejects_ = 0;
        return Update::INIT;
    }
    predict(t);
    // H = [I 0 0]: S = P_pp + R, K = P[:, 0:3] S^-1
    cv::Matx33d S;
    cv::Matx<double, 9, 3> PHt;
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 3; ++j) PHt(i, j) = P_(i, j);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) S(i, j) = P_(i, j) + R(i, j);
    const cv::Matx33d Si = S.inv(cv::DECOMP_CHOLESKY);
    const cv::Vec3d y = z - pos();
    if (y.dot(Si * y) > p_.nis_gate) {
        if (++rejects_ < p_.max_rejects) return Update::REJECT;
        reset();
        update(t, u, v, w_px, pix_std, p_own, R_b2n);
        return Update::RESTART;
    }
    rejects_ = 0;
    const cv::Matx<double, 9, 3> K = PHt * Si;
    x_ += K * y;
    cv::Matx<double, 9, 9> KH = cv::Matx<double, 9, 9>::zeros();
    for (int i = 0; i < 9; ++i)
        for (int j = 0; j < 3; ++j) KH(i, j) = K(i, j);
    P_ = (cv::Matx<double, 9, 9>::eye() - KH) * P_;
    P_ = 0.5 * (P_ + P_.t());
    n_++;
    return Update::UPDATE;
}

bool TargetKF3D::project(const cv::Vec3d& p_own, const cv::Matx33d& R_b2n, cv::Point2d& uv, double& range) const
{
    if (!ok_) return false;
    return cam_.project(pos(), p_own, R_b2n, uv, range);
}
