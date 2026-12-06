#!/usr/bin/env python3
"""Train YOLO11s-P2 for uav_vision_dectect and export it to ONNX.

  python3 train_yolo11.py DATA_YAML [--epochs 60] [--batch 16] [--name y11s_p2] [--project RUNS]
  python3 train_yolo11.py DATA_YAML --smoke        # 1 short epoch: checks train -> export -> C++ load

Starts from COCO yolo11s.pt (backbone + neck transfer; the P2 branch and the 1-class head start fresh).
Hyperparameters for 4-30 px targets:
  imgsz 640      the detector feeds 640 px tiles / ROIs, train at the same scale
  scale 0.5      random zoom 0.5-1.5: targets shrink to half size, not to noise (0.9 would)
  mosaic 1.0     close_mosaic 10: last epochs on plain images, like inference
  degrees 0      the camera horizon matters for the sky/ground prior, keep it
  fliplr 0.5, hsv default; no vertical flip (sky above, ground below)
Export: ONNX opset 17, static 1x3x640x640, no NMS (the C++ detector does its own NMS and reads
the [1, 5, 34000] YOLOv8/11 layout).
"""
import argparse
import os
import shutil

from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--weights", default=os.path.expanduser("~/yolo_retrain/weights/yolo11s.pt"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default=os.path.expanduser("~/yolo_retrain/runs"))
    ap.add_argument("--name", default="y11s_p2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.resume:
        model = YOLO(os.path.join(a.project, a.name, "weights", "last.pt"))
        model.train(resume=True)
    else:
        # ultralytics takes the scale from the file name: yolo11s-p2.yaml -> 's'
        cfg = os.path.join(a.project, "yolo11s-p2.yaml")
        os.makedirs(a.project, exist_ok=True)
        shutil.copy(os.path.join(HERE, "yolo11-p2.yaml"), cfg)
        model = YOLO(cfg).load(a.weights)
        kw = dict(data=a.data, imgsz=640, epochs=a.epochs, batch=a.batch, workers=a.workers,
                  project=a.project, name=a.name, exist_ok=True, single_cls=True,
                  optimizer="AdamW", lr0=0.001, cos_lr=True, warmup_epochs=2, patience=15,
                  scale=0.5, mosaic=1.0, close_mosaic=10, degrees=0.0, flipud=0.0, fliplr=0.5,
                  cache=False, plots=True, seed=0)
        if a.smoke:
            kw.update(epochs=1, batch=4, fraction=0.01, workers=2, name=a.name + "_smoke", plots=False)
        model.train(**kw)

    run_dir = os.path.join(a.project, a.name + ("_smoke" if a.smoke else ""))
    best = os.path.join(run_dir, "weights", "best.pt")
    onnx = YOLO(best).export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=True)
    print("ONNX:", onnx)


if __name__ == "__main__":
    main()
