"""Python mirror of TargetKF3D (src/target_kf3d.cpp): target position/velocity in NED from the image.

Same maths as the C++ class, used to validate and tune it offline on logged runs
(replay_kf3d.py) and to compute the motion-refiner features (train_refiner.py).

Camera: pinhole, principal point at the frame centre, R_c2b as in UavTopicSubscrib::ego_shift
(camera x -> body y, camera y -> body z, camera z -> body x, tilted up by camera_pitch_deg).
"""
import math

import numpy as np


def quat_to_R(qw, qx, qy, qz):
    """PX4 q = [w, x, y, z], FRD body -> NED (same as the odometry callback)."""
    w, x, y, z = qw, qx, qy, qz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Camera:
    def __init__(self, f, cols, rows, pitch_deg):
        self.f, self.cx, self.cy = f, cols / 2.0, rows / 2.0
        p = math.radians(pitch_deg)
        self.R_c2b = np.array([[0, math.sin(p), math.cos(p)],
                               [1, 0, 0],
                               [0, math.cos(p), -math.sin(p)]])

    def ray_ned(self, u, v, R_b2n):
        d = np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        d = R_b2n @ self.R_c2b @ d
        return d / np.linalg.norm(d)

    def project(self, P, p_own, R_b2n):
        c = self.R_c2b.T @ R_b2n.T @ (P - p_own)
        if c[2] < 0.1:
            return None
        return np.array([self.f * c[0] / c[2] + self.cx, self.f * c[1] / c[2] + self.cy]), float(np.linalg.norm(c))


class TargetKF3D:
    def __init__(self, cam, accel_std=6.0, range_rel_std=0.3, init_vel_std=10.0, target_width=0.98,
                 min_box_px=8.0, bearing_only_range_std=1e3, nis_gate=16.3, max_rejects=3):
        self.cam = cam
        self.accel_std = accel_std
        self.range_rel_std = range_rel_std
        self.init_vel_std = init_vel_std
        self.W = target_width
        self.min_box_px = min_box_px
        self.bo_std = bearing_only_range_std
        # chi2(3 dof) 99.9%: a measurement this far off (track jumped to another object, LightTrack on
        # the background) is not fused; max_rejects in a row restart the filter from the measurement
        self.nis_gate = nis_gate
        self.max_rejects = max_rejects
        self.reset()

    def reset(self):
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.t = None
        self.n = 0
        self.rejects = 0

    @property
    def ok(self):
        return self.t is not None

    def predict(self, t):
        if self.t is None:
            return
        dt = min(max(t - self.t, 0.0), 0.5)
        if dt <= 0:
            return
        F = np.eye(6)
        F[0:3, 3:6] = np.eye(3) * dt
        q = self.accel_std ** 2
        Q = np.zeros((6, 6))
        Q[0:3, 0:3] = np.eye(3) * q * dt ** 4 / 4
        Q[0:3, 3:6] = Q[3:6, 0:3] = np.eye(3) * q * dt ** 3 / 2
        Q[3:6, 3:6] = np.eye(3) * q * dt ** 2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def update(self, t, u, v, w_px, pix_std, p_own, R_b2n):
        """Box centre (u, v), width w_px. Returns 'init', 'update', 'reject', 'restart' or None (box too
        small to start a track)."""
        d = self.cam.ray_ned(u, v, R_b2n)
        size_ok = w_px >= self.min_box_px
        if size_ok:
            rho = self.cam.f * self.W / max(w_px, 1.0)
            sr = self.range_rel_std * rho
        elif self.ok:
            # bearing only: range from the state, along-ray std huge
            rho = max(1.0, float(np.dot(self.x[0:3] - p_own, d)))
            sr = self.bo_std
        else:
            return None
        z = p_own + rho * d
        st = rho * pix_std / self.cam.f
        D = np.outer(d, d)
        R = st * st * (np.eye(3) - D) + sr * sr * D
        if not self.ok:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.zeros((6, 6))
            self.P[0:3, 0:3] = R
            self.P[3:6, 3:6] = np.eye(3) * self.init_vel_std ** 2
            self.t = t
            self.n = 1
            self.rejects = 0
            return "init"
        self.predict(t)
        H = np.zeros((3, 6))
        H[:, 0:3] = np.eye(3)
        S = H @ self.P @ H.T + R
        Si = np.linalg.inv(S)
        y = z - H @ self.x
        if float(y @ Si @ y) > self.nis_gate:
            self.rejects += 1
            if self.rejects < self.max_rejects:
                return "reject"
            self.reset()
            self.update(t, u, v, w_px, pix_std, p_own, R_b2n)
            return "restart"
        self.rejects = 0
        K = self.P @ H.T @ Si
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        self.n += 1
        return "update"

    def project(self, p_own, R_b2n):
        if not self.ok:
            return None
        return self.cam.project(self.x[0:3], p_own, R_b2n)
