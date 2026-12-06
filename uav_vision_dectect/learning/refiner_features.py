"""Motion-refiner features (mirrors MotionRefiner::features in src/motion_refiner.cpp; keep in sync).

The refiner corrects the TargetKF3D image prediction: residual = (true centre - pred3) / size, from
  0     ln(size px) / 5                       size = max(w, h) of the 2D predicted box
  1     ln(range m) / 5                       TargetKF3D range
  2-4   target velocity / range, camera frame (rad/s): the target's own angular motion
  5-7   own velocity / range, camera frame    (rad/s): parallax of the own translation
  8-10  own angular rate, camera frame        (rad/s): from the attitude change over the frame
  11    time since the last 3D update, s (clipped to 1)
  12-31 last HIST updates, newest first: innovation (measurement - pred3) / size in u and v,
        age s (clipped to 1), valid flag
Output residual is clipped to +-OUT_CLIP in the C++ code.
"""
import math

import numpy as np

HIST = 5
N_FEAT = 12 + 4 * HIST
OUT_CLIP = 2.0


def rotvec(R):
    """Rotation vector (axis * angle) of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(a)
    if s < 1e-6:
        return np.zeros(3)
    return k * a / (2.0 * s)


def features(size, rng, v_tgt, v_own, R_b2n, R_prev, dt_frame, t_since_upd, hist, R_c2b):
    """hist: list of (du/size, dv/size, age_s), newest first."""
    f = np.zeros(N_FEAT, dtype=np.float32)
    rng = max(rng, 0.5)
    to_cam = R_c2b.T @ R_b2n.T
    f[0] = math.log(max(size, 1.0)) / 5.0
    f[1] = math.log(rng) / 5.0
    f[2:5] = to_cam @ v_tgt / rng
    f[5:8] = to_cam @ v_own / rng
    if R_prev is not None and dt_frame > 1e-3:
        # body rotation over the frame, R_prev^T R (body frame), expressed in the camera frame
        f[8:11] = R_c2b.T @ rotvec(R_prev.T @ R_b2n) / dt_frame
    f[11] = min(max(t_since_upd, 0.0), 1.0)
    for k, (du, dv, age) in enumerate(hist[:HIST]):
        o = 12 + 4 * k
        f[o:o + 4] = (np.clip(du, -5, 5), np.clip(dv, -5, 5), min(max(age, 0.0), 1.0), 1.0)
    return f
