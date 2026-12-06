#!/usr/bin/env python3
"""Export aerial_s_v1.pt to ONNX for the C++ AerialDetector and install it into the package.

    /home/temurkhan/Desktop/Projects/.venv/bin/python export_onnx.py [--pt PATH] [--imgsz 640]

Static 1x3xSxS input, opset 17 (ONNX Runtime 1.20 in the container supports up to 21). Prints the
input/output names and shapes as ONNX Runtime sees them: the C++ postprocessing is chosen from the
output shape ([1, N, 6] end-to-end, or [1, 4 + nc, A] raw, which needs NMS).
The .onnx is copied to uav_vision_dectect/model/aerial/ (git-ignored, installed by CMake).
"""
import argparse
import os
import shutil

from aerial_detector import DEFAULT_PARAMS, load_params

HERE = os.path.dirname(os.path.abspath(__file__))
DEST_DIR = os.path.join(HERE, "..", "model", "aerial")


def main():
    p = load_params(DEFAULT_PARAMS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default=os.path.expanduser(p["pt_path"]))
    ap.add_argument("--imgsz", type=int, default=int(p.get("imgsz", 640)))
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    from ultralytics import YOLO
    import onnxruntime as ort

    out = YOLO(a.pt, task="detect").export(format="onnx", imgsz=a.imgsz, opset=a.opset,
                                            dynamic=False, simplify=True, half=False)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print(f"input  {i.name} {i.shape} {i.type}")
    for o in sess.get_outputs():
        print(f"output {o.name} {o.shape} {o.type}")
    meta = sess.get_modelmeta().custom_metadata_map
    print("metadata:", {k: meta[k] for k in sorted(meta) if k in ("names", "imgsz", "end2end", "stride", "task")})

    os.makedirs(DEST_DIR, exist_ok=True)
    dst = os.path.join(DEST_DIR, os.path.basename(out))
    shutil.copy2(out, dst)
    print("installed:", os.path.normpath(dst))


if __name__ == "__main__":
    main()
