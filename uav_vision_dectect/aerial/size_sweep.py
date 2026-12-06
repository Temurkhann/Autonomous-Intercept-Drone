#!/usr/bin/env python3
"""Recall / box-width bias vs target size: val drones shrunk to 4-160 px, pasted into a 640 tile.

    /home/temurkhan/Desktop/Projects/.venv/bin/python size_sweep.py     # writes sweep.json in the cwd
"""
import sys, glob, os, json, random
sys.path.insert(0, "/home/temurkhan/Desktop/Projects/Autonomous-Intercept-Drone/uav_vision_dectect/aerial")
os.environ["YOLO_AUTOINSTALL"] = "false"
import cv2, numpy as np
from aerial_detector import AerialDetector
R = "/home/temurkhan/Desktop/Projects/datasets/aerial"
det = AerialDetector.from_params(conf=0.05)
random.seed(1)
imgs = sorted(glob.glob(R + "/images/val/*"))
random.shuffle(imgs)
SIZES = [4, 6, 8, 12, 16, 24, 32, 48, 64, 100, 160]
rows = []; n = 0
def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0: return 0
    i = iw * ih; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
for f in imgs:
    lf = f.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    if not os.path.exists(lf): continue
    L = [l.split() for l in open(lf)]
    dr = [l for l in L if l and l[0] == "0"]
    if len(dr) != 1 or len(L) != 1: continue   # one-drone images only (clean truth)
    img = cv2.imread(f)
    if img is None: continue
    h, w = img.shape[:2]
    cx, cy, bw, bh = [float(v) for v in dr[0][1:5]]
    bw *= w; bh *= h; cx *= w; cy *= h
    size0 = max(bw, bh)
    if size0 < 12: continue
    for s in SIZES:
        sc = s / size0
        if sc > 1.0: continue          # never upscale
        im = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ccx, ccy = cx*sc, cy*sc
        # 640 tile, drone at random spot, gray pad
        tile = np.full((640, 640, 3), 114, np.uint8)
        ox = random.randint(80, 560); oy = random.randint(80, 560)
        x0 = int(round(ox - ccx)); y0 = int(round(oy - ccy))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        ww = min(im.shape[1]-sx0, 640-dx0); hh = min(im.shape[0]-sy0, 640-dy0)
        if ww <= 0 or hh <= 0: continue
        tile[dy0:dy0+hh, dx0:dx0+ww] = im[sy0:sy0+hh, sx0:sx0+ww]
        gt = (ox - bw*sc/2, oy - bh*sc/2, ox + bw*sc/2, oy + bh*sc/2)
        ds = [d for d in det.detect(tile) if d.class_id == 0]
        best = None
        for d in ds:
            v = iou(d.bbox, gt)
            if v >= 0.3 and (best is None or d.confidence > best[0]):
                best = (d.confidence, d.bbox, v)
        fp = [d.confidence for d in ds if iou(d.bbox, gt) < 0.1]
        rows.append(dict(s=s, hit=best is not None, conf=best[0] if best else 0,
                         wr=((best[1][2]-best[1][0]) / (bw*sc)) if best else None,
                         wr_long=(max(best[1][2]-best[1][0], best[1][3]-best[1][1]) / (size0*sc)) if best else None,
                         nfp=len(fp), fpmax=max(fp) if fp else 0))
    n += 1
    if n >= 700: break
json.dump(rows, open("sweep.json", "w"))
print("images", n, "rows", len(rows))
