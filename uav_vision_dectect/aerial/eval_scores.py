#!/usr/bin/env python3
"""Score the aerial detector's per-box drone % on labelled real camera frames.

    /home/temurkhan/Desktop/Projects/.venv/bin/python eval_scores.py DIR [--model pt|onnx] [--out JSON]

DIR holds images/ and labels/ in YOLO format (one .txt per image: cls cx cy w h, normalised; classes
0 drone, 1 bird, 2 helicopter, 3 airplane). Detections are matched to the ground truth at IoU >= 0.5
(greedy, highest score first, one detection per box). Prints, in %:

  1. precision / recall per class           detector conf = aerial_conf (0.3), as the ROS node
  2. drone recall per true box size         <10, 10-20, 20-50, >50 px (longest side, original image px)
  3. calibration: drone_pct bin -> share of boxes that really are a drone (IoU >= 0.5 with a drone box)
  4. aerial_drone_pct_min sweep 20..80      a box is called a drone when drone_pct >= t (any arg-max
                                            class); precision / recall for the drone class

The detector runs once at --scan-conf (0.01) so that 3. and 4. see drone_pct values below aerial_conf
(the node never outputs those boxes). 1. and 2. use the subset with conf >= aerial_conf, which is exactly
what the node gets: in class-aware NMS a lower-scored box never suppresses a higher-scored one.
Result: --out (default logs/model_eval/eval_scores.json) + the tables on the terminal.
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np

from aerial_detector import DEFAULT_PARAMS, AerialDetector, load_params

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
SIZE_BINS = [("<10", 0, 10), ("10-20", 10, 20), ("20-50", 20, 50), (">50", 50, 1e9)]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def read_labels(path, w, h):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def greedy_match(dets, gts, thr):
    """dets: [(score, box)], gts: [box]; returns (matched det flags, matched gt flags)."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][0])
    dm, gm = [False] * len(dets), [False] * len(gts)
    for i in order:
        best, bj = thr, -1
        for j, g in enumerate(gts):
            if not gm[j]:
                v = iou(dets[i][1], g)
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            dm[i], gm[bj] = True, True
    return dm, gm


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def fmt(v):
    return "   -  " if v is None else f"{v:5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--model", choices=["pt", "onnx"], default="pt")
    ap.add_argument("--params", default=DEFAULT_PARAMS)
    ap.add_argument("--scan-conf", type=float, default=0.01)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (0 = all)")
    ap.add_argument("--out", default=os.path.join(REPO, "logs", "model_eval", "eval_scores.json"))
    a = ap.parse_args()

    p = load_params(a.params)
    names = list(p.get("class_names") or ["drone", "bird", "helicopter", "airplane"])
    nc = len(names)
    conf = float(p.get("conf", 0.3))
    over = dict(conf=a.scan_conf)
    if a.model == "onnx":
        over.update(model_path=os.path.join(HERE, "..", "model", "aerial", "aerial_s_v1.onnx"))
    det = AerialDetector.from_params(a.params, **over)

    imgs = sorted(f for f in glob.glob(os.path.join(a.dir, "images", "*")) if f.lower().endswith(IMG_EXT))
    if a.limit:
        imgs = imgs[:a.limit]
    if not imgs:
        sys.exit(f"no images in {os.path.join(a.dir, 'images')}")
    print(f"{len(imgs)} images, model {a.model} on {det.device}, scan conf {a.scan_conf}, node conf {conf}, "
          f"IoU >= {a.iou}")

    per_cls = {c: {"tp": 0, "fp": 0, "gt": 0, "gt_hit": 0} for c in range(nc)}
    size = {k: [0, 0] for k, _, _ in SIZE_BINS}           # [hit, total] drone GT
    calib = [[0, 0] for _ in range(10)]                    # [true drone, total] boxes per drone_pct bin
    sweep_t = list(range(20, 90, 10))
    sweep = {t: {"tp": 0, "fp": 0} for t in sweep_t}
    n_drone_gt = 0
    t0 = time.time()
    for k, f in enumerate(imgs):
        img = cv2.imread(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = read_labels(os.path.join(a.dir, "labels", os.path.splitext(os.path.basename(f))[0] + ".txt"), w, h)
        dets = det.detect(img)
        drone_gt = [g for c, g in gts if c == 0]
        n_drone_gt += len(drone_gt)

        # 1. + 2. node output (conf >= aerial_conf), per class
        node = [d for d in dets if d.confidence >= conf]
        for c in range(nc):
            dc = [(d.confidence, d.bbox) for d in node if d.class_id == c]
            gc = [g for cc, g in gts if cc == c]
            dm, gm = greedy_match(dc, gc, a.iou)
            per_cls[c]["tp"] += sum(dm)
            per_cls[c]["fp"] += len(dm) - sum(dm)
            per_cls[c]["gt"] += len(gc)
            per_cls[c]["gt_hit"] += sum(gm)
            if c == 0:
                for g, hit in zip(gc, gm):
                    s = max(g[2] - g[0], g[3] - g[1])
                    for key, lo, hi in SIZE_BINS:
                        if lo <= s < hi:
                            size[key][0] += hit
                            size[key][1] += 1

        # 3. calibration: every scanned box (any arg-max class) by its drone_pct
        for d in dets:
            if d.drone_pct < 0:
                continue
            b = min(9, int(d.drone_pct // 10))
            calib[b][1] += 1
            calib[b][0] += any(iou(d.bbox, g) >= a.iou for g in drone_gt)

        # 4. sweep: boxes with drone_pct >= t are "drone"; one-to-one against drone GT
        for t in sweep_t:
            dt = [(d.drone_pct, d.bbox) for d in dets if d.drone_pct >= t]
            dm, _ = greedy_match(dt, drone_gt, a.iou)
            sweep[t]["tp"] += sum(dm)
            sweep[t]["fp"] += len(dm) - sum(dm)
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(imgs)} images, {time.time() - t0:.0f} s", flush=True)

    rep = {"dir": os.path.abspath(a.dir), "images": len(imgs), "model": a.model, "node_conf": conf,
           "scan_conf": a.scan_conf, "iou": a.iou,
           "drone_pct_min": p.get("drone_pct_min", 50.0), "uncertain_pct_min": p.get("uncertain_pct_min", 30.0),
           "per_class": {}, "drone_recall_by_size_px": {}, "calibration": {}, "drone_pct_min_sweep": {}}
    print(f"\n1. Klasslar bo'yicha (conf >= {conf}, IoU >= {a.iou})")
    print(f"   {'klass':<11}{'GT':>7}{'aniqlash':>10}{'precision':>11}{'recall':>9}")
    for c in range(nc):
        s = per_cls[c]
        pr, rc = pct(s["tp"], s["tp"] + s["fp"]), pct(s["gt_hit"], s["gt"])
        rep["per_class"][names[c]] = {"gt": s["gt"], "dets": s["tp"] + s["fp"], "precision_pct": pr, "recall_pct": rc}
        print(f"   {names[c]:<11}{s['gt']:>7}{s['tp'] + s['fp']:>10}{fmt(pr):>11}{fmt(rc):>9}")

    print(f"\n2. Drone recall, box o'lchami bo'yicha (eng uzun tomoni, asl kadr px)")
    for key, _, _ in SIZE_BINS:
        hit, tot = size[key]
        rep["drone_recall_by_size_px"][key] = {"gt": tot, "recall_pct": pct(hit, tot)}
        print(f"   {key + ' px':<10} GT {tot:>6}   recall {fmt(pct(hit, tot))}")

    print(f"\n3. Kalibrlash: drone_pct oralig'i -> haqiqiy dron ulushi (barcha box'lar, scan conf {a.scan_conf})")
    for i, (good, tot) in enumerate(calib):
        key = f"{10 * i}-{10 * i + 10}"
        rep["calibration"][key] = {"boxes": tot, "true_drone_pct": pct(good, tot)}
        print(f"   {key + '%':<8} box'lar {tot:>7}   haqiqiy dron {fmt(pct(good, tot))}")

    print(f"\n4. aerial_drone_pct_min bo'yicha drone precision / recall (drone GT {n_drone_gt})")
    for t in sweep_t:
        s = sweep[t]
        pr, rc = pct(s["tp"], s["tp"] + s["fp"]), pct(s["tp"], n_drone_gt)
        rep["drone_pct_min_sweep"][str(t)] = {"called_drone": s["tp"] + s["fp"], "precision_pct": pr, "recall_pct": rc}
        mark = "  <- config" if t == float(rep["drone_pct_min"]) else ""
        print(f"   >= {t}%   drone deb topilgan {s['tp'] + s['fp']:>7}   precision {fmt(pr)}   recall {fmt(rc)}{mark}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(f"\n-> {a.out}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
