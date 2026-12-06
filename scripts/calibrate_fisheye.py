#!/usr/bin/env python3
"""Fisheye lens calibration from chessboard photos -> JSON for make_camera_profile.py (--lens-calib).

    /home/temurkhan/Desktop/Projects/.venv/bin/python scripts/calibrate_fisheye.py IMG_DIR \
        --board 9x6 --square 0.025 [--out lens_imx477.json] [--debug DIR]

IMG_DIR: 15-40 photos of a flat printed chessboard (inner corners COLSxROWS, square side in metres), taken with the
SAME sensor mode as flight (e.g. 4056x3040 for imx477_zoom, 2028x1520 for imx477_wide). Cover the whole image,
especially the corners and edges, and tilt the board. Model: OpenCV fisheye (Kannala-Brandt), theta_d =
theta * (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8), r = f * theta_d, centre (cx, cy).

The report compares the fit with the equidistant assumption of uav_camera (`lens: equidistant`, diag FOV):
if the radial error stays below ~1-2 px up to the field you use, equidistant is enough; otherwise use the JSON
(`lens: kannala`).
"""
import argparse
import glob
import json
import math
import os
import sys

import cv2
import numpy as np


def calibrate(objpoints, imgpoints, size):
    """objpoints: list of (N,1,3) float64, imgpoints: list of (N,1,2) float64, size: (w, h)."""
    K = np.eye(3)
    D = np.zeros((4, 1))
    ns = cv2.fisheye if hasattr(cv2.fisheye, "CALIB_FIX_SKEW") else cv2   # 4.x: cv2.fisheye.*, 5.x: cv2.*
    flags = ns.CALIB_RECOMPUTE_EXTRINSIC | ns.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    rms, K, D, _, _ = cv2.fisheye.calibrate(objpoints, imgpoints, size, K, D, flags=flags, criteria=crit)
    return rms, K, D.reshape(4)


def lens_json(rms, K, D, size, n_images):
    w, h = size
    f, cx, cy = float(K[0, 0]), float(K[0, 2]), float(K[1, 2])
    k = [float(v) for v in D]

    def radius(theta):
        t2 = theta * theta
        return f * theta * (1 + k[0] * t2 + k[1] * t2 ** 2 + k[2] * t2 ** 3 + k[3] * t2 ** 4)

    half_diag = 0.5 * math.hypot(w, h)
    # field angle at the diagonal edge of the sensor (monotonic radius): solve radius(theta) = half_diag
    lo, hi = 0.0, math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if radius(mid) < half_diag else (lo, mid)
    diag_fov = math.degrees(2 * lo)
    f_eq = half_diag / math.radians(diag_fov / 2)          # the equidistant model with the same diag FOV
    dev = {}
    for deg in (10, 20, 30, 40, 50, 60, 70, 80):
        th = math.radians(deg)
        if radius(th) <= half_diag:
            dev[str(deg)] = round(radius(th) - f_eq * th, 2)
    return {"image_width": w, "image_height": h, "f_px": f, "cx": cx, "cy": cy, "k": k,
            "rms_px": float(rms), "n_images": n_images, "diag_fov_deg": diag_fov,
            "equidistant_f_px": f_eq, "equidistant_radial_error_px": dev}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("img_dir")
    ap.add_argument("--board", default="9x6", help="inner corners COLSxROWS")
    ap.add_argument("--square", type=float, default=0.025, help="square side, m")
    ap.add_argument("--out", default="lens_calib.json")
    ap.add_argument("--debug", help="write the detected-corner overlays here")
    a = ap.parse_args()

    cols, rows = (int(v) for v in a.board.lower().split("x"))
    grid = np.zeros((1, cols * rows, 3), np.float64)
    grid[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square
    files = sorted(f for f in glob.glob(os.path.join(a.img_dir, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")))
    obj, img, size = [], [], None
    for f in files:
        im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if size is None:
            size = (im.shape[1], im.shape[0])
        elif (im.shape[1], im.shape[0]) != size:
            print(f"skip {os.path.basename(f)}: {im.shape[1]}x{im.shape[0]} != {size[0]}x{size[1]}")
            continue
        ok, c = cv2.findChessboardCornersSB(im, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not ok:
            print(f"no board: {os.path.basename(f)}")
            continue
        obj.append(grid.copy())
        img.append(c.reshape(1, -1, 2).astype(np.float64))
        if a.debug:
            os.makedirs(a.debug, exist_ok=True)
            vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            cv2.drawChessboardCorners(vis, (cols, rows), c, True)
            cv2.imwrite(os.path.join(a.debug, os.path.basename(f)), cv2.resize(vis, None, fx=0.25, fy=0.25))
    if len(obj) < 10:
        sys.exit(f"only {len(obj)} usable images (need >= 10, better 20-40)")
    try:
        rms, K, D = calibrate(obj, img, size)
    except cv2.error as e:   # typical: ill-conditioned view set; drop images or add more tilt
        sys.exit(f"calibration failed: {e}")
    out = lens_json(rms, K, D, size, len(obj))
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"{len(obj)} images, RMS reprojection {rms:.3f} px (good: < 0.5)")
    print(f"f = {out['f_px']:.1f} px, centre ({out['cx']:.1f}, {out['cy']:.1f}) vs image centre "
          f"({size[0] / 2:.1f}, {size[1] / 2:.1f}), k = {[round(v, 5) for v in out['k']]}")
    print(f"diagonal FOV {out['diag_fov_deg']:.1f} deg (assumed 160); equidistant f = {out['equidistant_f_px']:.1f} px")
    print("radial error of the equidistant assumption (px) by field angle: " +
          ", ".join(f"{d}deg {v:+.1f}" for d, v in out["equidistant_radial_error_px"].items()))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
