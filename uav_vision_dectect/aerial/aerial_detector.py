#!/usr/bin/env python3
"""AerialDetector: Ultralytics YOLO26s aerial model (drone / bird / helicopter / airplane).

Python reference of the C++ AerialDetector (src/aerial_detector.cpp): same settings, same output.
Settings come from the uav_vision_dectect params file (config/params.yaml, `aerial_*` keys), so the
ROS node and this class read one source.

    from aerial_detector import AerialDetector
    det = AerialDetector.from_params()            # config/params.yaml next to this package
    for d in det.detect(frame_bgr):               # list[Detection], original frame pixels
        print(d.class_name, d.confidence, d.bbox, d.drone_pct, d.verdict)
    for d in det.track(frame_bgr):                # same + track_id (Ultralytics tracker, persist=True)
        ...

Per box scores: drone_pct = drone class score x 100 of the box's own anchor (after NMS), top_other_class /
top_other_pct = best of the other classes. The class scores are independent sigmoids, so "not a drone"
is never 100 - drone_pct. verdict: DRONE (drone_pct >= aerial_drone_pct_min), NOANIQ (>= aerial_uncertain_pct_min),
else DRONE EMAS.

Runs in the project venv (/home/temurkhan/Desktop/Projects/.venv: ultralytics 8.4, torch CUDA).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PARAMS = os.path.join(HERE, "..", "config", "params.yaml")
NODE_NAME = "uav_vision_dectect"
VERDICTS = ("DRONE", "NOANIQ", "DRONE EMAS")


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple  # (x1, y1, x2, y2), original frame pixels
    track_id: Optional[int] = None
    drone_pct: float = -1.0          # -1: scores unavailable (end-to-end model output)
    top_other_class: int = -1
    top_other_pct: float = -1.0
    verdict: str = ""


def load_params(path: str = DEFAULT_PARAMS) -> dict:
    """`aerial_*` keys of the node's ros__parameters, prefix stripped."""
    with open(path) as f:
        doc = yaml.safe_load(f)
    p = doc[NODE_NAME]["ros__parameters"]
    return {k[len("aerial_"):]: v for k, v in p.items() if k.startswith("aerial_")}


def drone_verdict(drone_pct: float, drone_min: float, uncertain_min: float) -> str:
    if drone_pct >= drone_min:
        return VERDICTS[0]
    if drone_pct >= uncertain_min:
        return VERDICTS[1]
    return VERDICTS[2]


def _scored_classes():
    """DetectionPredictor that keeps the class scores of every box NMS kept (result.cls_scores, [n, nc]),
    and a Results subclass whose slicing (used by the tracker: result[idx]) slices those scores too."""
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.utils import nms

    class ScoredResults(Results):
        def __getitem__(self, idx):
            r = super().__getitem__(idx)
            r.__class__ = ScoredResults
            s = getattr(self, "cls_scores", None)
            r.cls_scores = None if s is None else s[idx]
            return r

    class ScoredPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            raw = preds[0] if isinstance(preds, (list, tuple)) else preds   # [B, 4 + nc, A], scores sigmoid
            end2end = getattr(self.model, "end2end", False)
            out = nms.non_max_suppression(
                raw, self.args.conf, kwargs.pop("iou", self.args.iou), self.args.classes,
                self.args.agnostic_nms, max_det=self.args.max_det, nc=0, end2end=end2end,
                return_idxs=not end2end)
            out, keep = (out, None) if end2end else out
            if not isinstance(orig_imgs, list):
                from ultralytics.utils import ops
                orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
            results = self.construct_results(out, img, orig_imgs, **kwargs)
            nc = len(self.model.names)
            for b, r in enumerate(results):
                r.__class__ = ScoredResults
                # keep[b]: anchor index of each kept box, in the order of r.boxes
                r.cls_scores = None if keep is None else \
                    raw[b, 4:4 + nc, keep[b].view(-1).long()].T.float().cpu().numpy()
            return results

    return ScoredPredictor


class AerialDetector:
    def __init__(self, model_path: str, imgsz: int = 640, conf: float = 0.3,
                 device: Optional[str] = None, class_names: Optional[Sequence[str]] = None,
                 iou: float = 0.45, half: bool = False, drone_pct_min: float = 50.0,
                 uncertain_pct_min: float = 30.0):
        import torch
        from ultralytics import YOLO

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"aerial model not found: {model_path}")
        self.model = YOLO(model_path, task="detect")
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.half = bool(half) and self.device != "cpu"
        self.drone_pct_min = float(drone_pct_min)
        self.uncertain_pct_min = float(uncertain_pct_min)
        self._predictor = _scored_classes()
        names = self.model.names
        self.class_names = list(class_names) if class_names else [names[i] for i in sorted(names)]
        if len(self.class_names) != len(names):
            raise ValueError(f"config has {len(self.class_names)} class names, model has {len(names)}: {names}")

    @classmethod
    def from_params(cls, params_path: str = DEFAULT_PARAMS, **override) -> "AerialDetector":
        p = load_params(params_path)
        kw = dict(model_path=os.path.expanduser(p["pt_path"]), imgsz=p.get("imgsz", 640),
                  conf=p.get("conf", 0.3), class_names=p.get("class_names"), iou=p.get("iou", 0.45),
                  drone_pct_min=p.get("drone_pct_min", 50.0), uncertain_pct_min=p.get("uncertain_pct_min", 30.0))
        kw.update(override)
        return cls(**kw)

    def _predict_kw(self) -> dict:
        kw = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device, verbose=False,
                  predictor=self._predictor)
        if self.half:   # Ultralytics 8.4 warns on any `half` key
            kw["half"] = True
        return kw

    def _to_detections(self, result, with_ids: bool) -> list:
        b = result.boxes
        if b is None or len(b) == 0:
            return []
        xyxy = b.xyxy.cpu().numpy()
        conf = b.conf.cpu().numpy()
        cls = b.cls.cpu().numpy().astype(int)
        ids = b.id.cpu().numpy().astype(int) if (with_ids and b.id is not None) else [None] * len(b)
        scores = getattr(result, "cls_scores", None)
        out = []
        for k, (box, s, c, i) in enumerate(zip(xyxy, conf, cls, ids)):
            d = Detection(int(c), self.class_names[int(c)], float(s), tuple(float(v) for v in box),
                          None if i is None else int(i))
            if scores is not None and len(scores) == len(xyxy):
                pct = 100.0 * scores[k]
                d.drone_pct = float(pct[0])
                j = int(np.argmax(pct[1:])) + 1
                d.top_other_class, d.top_other_pct = j, float(pct[j])
                d.verdict = drone_verdict(d.drone_pct, self.drone_pct_min, self.uncertain_pct_min)
            out.append(d)
        return out

    def detect(self, frame: np.ndarray) -> list:
        """frame: BGR uint8 HxWx3 (OpenCV). Boxes in original frame pixels."""
        r = self.model.predict(frame, **self._predict_kw())[0]
        return self._to_detections(r, with_ids=False)

    def track(self, frame: np.ndarray, tracker: str = "bytetrack.yaml") -> list:
        """detect() + track_id from the Ultralytics tracker; call on consecutive frames."""
        r = self.model.track(frame, persist=True, tracker=tracker, **self._predict_kw())[0]
        return self._to_detections(r, with_ids=True)


if __name__ == "__main__":
    import argparse
    import cv2

    ap = argparse.ArgumentParser(description="Run AerialDetector on images")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--params", default=DEFAULT_PARAMS)
    a = ap.parse_args()
    det = AerialDetector.from_params(a.params)
    for path in a.images:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: unreadable")
            continue
        for d in det.detect(img):
            other = det.class_names[d.top_other_class] if d.top_other_class >= 0 else "-"
            print(f"{path}: {d.class_name} {d.confidence:.3f} "
                  f"[{d.bbox[0]:.1f} {d.bbox[1]:.1f} {d.bbox[2]:.1f} {d.bbox[3]:.1f}] "
                  f"drone {d.drone_pct:.1f}% top_other {other} {d.top_other_pct:.1f}% -> {d.verdict}")
