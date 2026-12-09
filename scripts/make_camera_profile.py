#!/usr/bin/env python3
"""Write a camera/board profile for bringup.launch.py (profile:=NAME).

The detector and guidance were tuned for one camera (1920x1080, HFOV 116 deg, f = 599.9 px). Line-of-sight
angles need the real focal length, and every gain or limit given in pixels scales with it:
  pixel rates / shifts (detector Kalman)  x  f_new / f_base
  per-pixel gains (vision_png yaw / ey)   x  f_base / f_new
The base values are read from the packages' config/params.yaml, so re-run this after retuning them.

    python3 scripts/make_camera_profile.py NAME --width 1280 --height 720 --hfov 66 --pitch 35 \
        --latency 0.06 --source libcamera [--cpu] [--fps 30] [--det-fps 5]

Fisheye camera (IMX477 160 deg): --capture 4056x3040 --lens-fov 160 --focal 1815 (central pinhole view) or
--capture 2028x1520 --lens-fov 160 --hfov 90 (wide); see docs/IMX477.md.

Calibrated lens: add --lens-calib lens.json (scripts/calibrate_fisheye.py, same sensor mode as --capture); it
replaces the equidistant assumption (`lens: kannala`). Real target size: --target-width M (apparent width, m)
sets uav_vision_png target_width_m and uav_vision_dectect kf3d_target_width (default 0.98 = the simulator
target: a 0.4 m drone would then read 2.5x too far).

Writes uav_bringup/config/profiles/NAME.yaml (rebuild uav_bringup, or use colcon --symlink-install).
"""
import argparse
import json
import math
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DET = "uav_vision_dectect"
PNG = "uav_vision_png"
RL = "uav_rl_guidance"

DET_SCALE_UP = ["kf_accel_pos", "kf_max_vel_px", "kf_init_vel_std", "ego_max_shift_px"]   # x f_new/f_base
BASE_DET_FPS = 60.0                                                                        # tuning rate
FRAME_COUNTS = {"lost_max_misses": 2, "search_max_misses": 10, "sot_max_frames": 10}        # key: minimum
PNG_SCALE_DOWN = ["k1_yaw", "k2_yaw", "k_ey", "k1_yaw_close"]                              # x f_base/f_new


def load(pkg):
    with open(os.path.join(ROOT, pkg, "config", "params.yaml")) as f:
        return yaml.safe_load(f)[pkg]["ros__parameters"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--hfov", type=float, help="horizontal field of view of the delivered image, deg")
    ap.add_argument("--focal", type=float, help="focal length in px (from calibration), instead of --hfov")
    ap.add_argument("--pitch", type=float, required=True, help="camera up-tilt relative to the body, deg")
    ap.add_argument("--latency", type=float, required=True,
                    help="capture -> header.stamp delay, s (uav_camera stamps at grab: exposure + driver)")
    ap.add_argument("--source", default="/dev/video0", help="uav_camera source: /dev/videoN | libcamera | pipeline")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fourcc", default="MJPG")
    ap.add_argument("--flip", type=int, default=-2)
    ap.add_argument("--capture", help="sensor mode WxH asked from the camera when it differs from --width/--height "
                                      "(e.g. 4056x3040); the node remaps/crops it to the published size")
    ap.add_argument("--lens-fov", type=float,
                    help="fisheye (equidistant) lens FOV across the sensor diagonal, deg: uav_camera remaps the "
                         "capture to a virtual pinhole camera; --focal / --hfov then describe that pinhole view")
    ap.add_argument("--lens-calib", help="JSON from scripts/calibrate_fisheye.py: use the calibrated fisheye model "
                                         "instead of the equidistant --lens-fov assumption")
    ap.add_argument("--target-width", type=float,
                    help="apparent width of the real target, m (range = f * width / box width)")
    ap.add_argument("--exposure-us", type=int,
                    help="libcamera only: fixed exposure time in microseconds (turns auto exposure off); short = less "
                         "motion blur on a fast target, needs --gain (dark image otherwise)")
    ap.add_argument("--gain", type=float, help="libcamera only: analogue gain used with --exposure-us (e.g. 4.0)")
    ap.add_argument("--cpu", action="store_true", help="CPU-only board: no CUDA / TensorRT")
    ap.add_argument("--det-fps", type=float,
                    help="images per second the detector really processes on this board (detector_frames.csv); "
                         "frame-count limits tuned at 60 are rescaled to the same time")
    a = ap.parse_args()
    if (a.hfov is None) == (a.focal is None):
        sys.exit("give exactly one of --hfov / --focal")
    if a.lens_calib and a.lens_fov:
        sys.exit("give --lens-calib or --lens-fov, not both")
    if a.target_width is not None and not 0.05 <= a.target_width <= 5.0:
        sys.exit("--target-width is the target's apparent width in metres (0.05 .. 5)")

    f_new = a.focal if a.focal else (a.width / 2) / math.tan(math.radians(a.hfov / 2))
    det, png = load(DET), load(PNG)
    f_base = float(png["focal_length"])
    if abs(float(det["focal_length"]) - f_base) > 1e-6:
        sys.exit(f"base focal_length differs: {DET} {det['focal_length']} vs {PNG} {f_base}")
    s = f_new / f_base

    d = {"focal_length": round(f_new, 1), "camera_pitch_deg": a.pitch, "image_latency_s": a.latency}
    d.update({k: round(float(det[k]) * s, 1) for k in DET_SCALE_UP})
    if a.cpu:
        d.update({"yolo_use_tensorrt": False, "yolo_use_cuda": False})
    if a.det_fps:
        k = a.det_fps / BASE_DET_FPS
        for key, lo in FRAME_COUNTS.items():
            d[key] = max(lo, int(round(float(det[key]) * k)))
        # NO_CAMERA is declared when no image arrived for stale_timeout_s; one slow inference must not trip it
        d["stale_timeout_s"] = round(max(float(det["stale_timeout_s"]), 3.0 / a.det_fps), 2)
    if a.target_width is not None:
        d["kf3d_target_width"] = a.target_width
    p = {"focal_length": round(f_new, 1), "camera_pitch_deg": a.pitch, "image_latency_s": a.latency,
         "image_width": a.width, "image_height": a.height}
    p.update({k: round(float(png[k]) / s, 6) for k in PNG_SCALE_DOWN})
    if a.cpu:
        # A CPU board processes a few images per second: confirm a re-lock on 2 new images, not 6
        p["relock_confirm_frames"] = 2
    if a.target_width is not None:
        p["target_width_m"] = a.target_width
    r = {"focal_length": round(f_new, 1), "image_width": a.width, "image_height": a.height}
    cam = {"source": a.source, "width": a.width, "height": a.height, "fps": a.fps, "fourcc": a.fourcc,
           "flip": a.flip}

    if a.exposure_us is not None or a.gain is not None:
        if a.source != "libcamera":
            sys.exit("--exposure-us / --gain only work with --source libcamera")
        if a.exposure_us is None or a.gain is None:
            sys.exit("--exposure-us and --gain go together (manual exposure needs both)")
        cam["libcamera_controls"] = f"ae-enable=false exposure-time={a.exposure_us} analogue-gain={a.gain}"
    if a.capture:
        cw, ch = (int(v) for v in a.capture.lower().split("x"))
        cam.update({"capture_width": cw, "capture_height": ch})
    if a.lens_calib:
        c = json.load(open(a.lens_calib))
        if a.capture and (c["image_width"], c["image_height"]) != tuple(int(v) for v in a.capture.lower().split("x")):
            print(f"warning: calibration is for {c['image_width']}x{c['image_height']}, --capture is {a.capture}; "
                  "uav_camera scales it by the width ratio (same field of view only)", file=sys.stderr)
        cam.update({"lens": "kannala", "lens_calib_width": c["image_width"], "lens_calib_height": c["image_height"],
                    "lens_f_px": round(c["f_px"], 3), "lens_cx": round(c["cx"], 3), "lens_cy": round(c["cy"], 3),
                    "lens_k": [round(v, 8) for v in c["k"]], "out_focal_px": round(f_new, 1)})
    elif a.lens_fov:
        cam.update({"lens": "equidistant", "lens_diag_fov_deg": a.lens_fov, "out_focal_px": round(f_new, 1)})

    out = {DET: {"ros__parameters": d}, PNG: {"ros__parameters": p}, RL: {"ros__parameters": r},
           "uav_camera": {"ros__parameters": cam}}
    path = os.path.join(ROOT, "uav_bringup", "config", "profiles", a.name + ".yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hfov = math.degrees(2 * math.atan((a.width / 2) / f_new))
    with open(path, "w") as f:
        f.write(f"# Generated by scripts/make_camera_profile.py: {' '.join(sys.argv[1:])}\n"
                f"# {a.width}x{a.height}, HFOV {hfov:.1f} deg -> f = {f_new:.1f} px "
                f"(base f = {f_base} px, pixel parameters x {s:.4f})\n"
                f"# Loaded after each package's params.yaml: only these keys change.\n")
        yaml.safe_dump(out, f, sort_keys=False)
    print(f"{path}: f = {f_new:.1f} px (HFOV {hfov:.1f} deg), scale {s:.4f}")


if __name__ == "__main__":
    main()
