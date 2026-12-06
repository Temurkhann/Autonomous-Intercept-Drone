#!/usr/bin/env python3
"""Recover a trainable YOLOv5 checkpoint from the exported GDUT_UAV.onnx.

Only the ONNX export of the detector exists (no .pt), and training from COCO weights on
simulator frames only would lose what the model learnt from real drone images. The export is a
YOLOv5s (nc=1) with Conv+BN fused: every `model.X...conv` has a weight and a bias. Loading it into
an unfused YOLOv5s is exact when each BatchNorm is set to identity-plus-bias:
  gamma = 1, beta = fused bias, running_mean = 0, running_var = 1 - eps
Training then continues with ordinary BN statistics.

  python onnx_to_pt.py GDUT_UAV.onnx OUT.pt  (run from the yolov5 repo, or with it on PYTHONPATH)
Checks: max |ONNX output - PyTorch output| on a random image.
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

from models.yolo import Model


def main(onnx_path, out_path):
    m = onnx.load(onnx_path)
    w = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    model = Model("models/yolov5s.yaml", ch=3, nc=1).eval()
    sd = model.state_dict()
    used = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            wk, bk = name + ".weight", name + ".bias"
            if wk not in w:
                raise KeyError(f"{wk} missing in ONNX")
            mod.weight.data = torch.from_numpy(w[wk].copy())
            used |= {wk, bk}
            bn_name = name.rsplit(".", 1)[0] + ".bn"
            bn = dict(model.named_modules()).get(bn_name)
            if bn is not None and mod.bias is None:
                bn.weight.data.fill_(1.0)
                bn.bias.data = torch.from_numpy(w[bk].copy())
                bn.running_mean.zero_()
                bn.running_var.fill_(1.0 - bn.eps)
            else:
                mod.bias.data = torch.from_numpy(w[bk].copy())
    # Anchors: GDUT was trained with its own (small) anchors. The export holds the anchor grids in
    # px as model.24.lifted_tensor_{1,3,5} with shape (1, 3, ny, nx, 2)
    det = model.model[-1]
    grids = [w[f"model.24.lifted_tensor_{k}"] for k in (1, 3, 5)]
    anchors_px = torch.tensor(np.stack([g[0, :, 0, 0, :] for g in grids]), dtype=torch.float32)
    det.anchors[:] = anchors_px / det.stride.view(-1, 1, 1)
    model.yaml["anchors"] = [[round(float(v), 2) for v in lvl.reshape(-1)] for lvl in anchors_px]
    print("anchors (px):", model.yaml["anchors"])
    used |= {f"model.24.lifted_tensor_{k}" for k in range(6)}
    unused = [k for k in w if k.startswith("model.") and k not in used]
    if unused:
        print("WARNING: ONNX weights not loaded:", unused[:10])
    del sd

    # Compare outputs on one input (eval mode, same letterboxed tensor)
    x = np.random.RandomState(0).rand(1, 3, 640, 640).astype(np.float32)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ref = sess.run(["output"], {sess.get_inputs()[0].name: x})[0]
    with torch.no_grad():
        out = model(torch.from_numpy(x))[0].numpy()
    print("output shapes", ref.shape, out.shape, "max abs diff", float(np.abs(ref - out).max()),
          "max obj diff", float(np.abs(ref[..., 4] - out[..., 4]).max()))

    model.nc, model.names = 1, {0: "drone"}   # train.py / val.py read these attributes
    ckpt = {"epoch": -1, "best_fitness": None, "model": model.half(), "ema": None,
            "updates": None, "optimizer": None, "opt": None, "git": None, "date": None}
    torch.save(ckpt, out_path)
    print("saved", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
