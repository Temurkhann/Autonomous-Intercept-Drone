# aerial_s_v1 detector

Ultralytics YOLO26s, 4 classes (0 drone, 1 bird, 2 helicopter, 3 airplane), trained at 640.
Replaces the 1-class YOLOv5 (`poligon_ft_v2`) in `uav_vision_dectect`; only `drone` is handed to the
tracker, the other classes are counted and logged.

| file | what |
|---|---|
| `aerial_detector.py` | Python `AerialDetector`: `detect(frame)`, `track(frame)` (Ultralytics, `persist=True`) |
| `../src/aerial_detector.cpp` | C++ `AerialDetector` (ONNX Runtime, TensorRT FP16 -> CUDA -> CPU), used by the node |
| `export_onnx.py` | `.pt` -> `../model/aerial/aerial_s_v1.onnx` (static 640, opset 17), prints the I/O shapes |
| `model_report.py` | per-run report + `logs/model_eval/history.csv` (`--truth CSV` for labelled frames) |

Settings: `../config/params.yaml`, keys `detector_backend` and `aerial_*` (read by the node and by
`AerialDetector.from_params()`). Model files are git-ignored; the `.pt` path is `aerial_pt_path`.

## Exported model

`output0 [1, 8, 8400]`: raw head (cx, cy, w, h + 4 class scores), **not** end-to-end, so the C++
side applies class-aware NMS (`aerial_iou` 0.45) as Ultralytics does.

## Commands

```bash
VENV=/home/temurkhan/Desktop/Projects/.venv/bin/python
$VENV export_onnx.py                                   # after retraining the .pt
# then build in the container: colcon build --packages-select uav_vision_dectect
python3 model_report.py RUN_DIR [--truth CSV]      # report of a run, appends to logs/model_eval/history.csv
```

## Limitations (measured 2026-12-03, `size_sweep.py`)

Method: 700 val images with exactly one drone, each shrunk (INTER_AREA, never upscaled) so the drone's
long side is 4-160 px, pasted at a random spot into a 640x640 tile, 6412 inferences. Detection = drone
box with IoU >= 0.3. Recall is **lower than the native-crop numbers** (shrinking removes context), so
read it as relative, not absolute.

| target, px | recall conf>=0.3 | >=0.5 | >=0.6 | median conf | box width / true | FP (conf>=0.3) |
|---|---|---|---|---|---|---|
| 4 | 2% | 0% | 0% | 0.37 | 1.19 | 5.0% |
| 6 | 10% | 5% | 1% | 0.49 | 1.03 | 1.6% |
| 8 | 20% | 12% | 4% | 0.53 | 1.06 | 0.1% |
| 12 | 39% | 32% | 21% | 0.60 | 1.04 | 0.1% |
| 16 | 50% | 44% | 39% | 0.68 | 1.03 | 0.4% |
| 32 | 66% | 57% | 52% | 0.71 | 1.00 | 0.2% |
| 64 | 76% | 69% | 62% | 0.74 | 1.00 | 0.0% |
| 160 | 92% | 88% | 83% | 0.79 | 1.00 | 0.8% |

- Reliable detection starts at ~30-50 px; at 12 px with `det_init_thresh` 0.5 only ~32% of frames hit.
- Box width is unbiased (median 0.99-1.06 above 8 px, p10-p90 0.86-1.12), unlike the old YOLOv5
  (1.4-1.5x below 30 px). Range `f*W/w` therefore has ~+-12% random error, no systematic bias.
  Not covered: <15 m / 50-100+ px range (needs real video or hardware).
- Other known weak points: tile-sized FP boxes (~636 px) on an empty scene, wide ~2:1 FP boxes on
  screens/bezels at conf 0.65-0.78 (no hard-negative retraining yet), val `drone_pct` >= 50 recall 67%.
- Pi 5: YOLO26s 640 was ~100 ms/frame on an x86 laptop CPU, so YOLO26n / INT8 is likely needed.

### Range at which the target reaches N px (`px = f*W/R`, W = 0.4 m assumed)

| target | imx477_zoom (f 1815) | webcam (f 914) | imx477_wide (f 640) |
|---|---|---|---|
| 8 px (recall ~20%) | 91 m | 46 m | 32 m |
| 12 px (~39%) | 61 m | 30 m | 21 m |
| 16 px (~50%) | 45 m | 23 m | 16 m |
| 32 px (~66%) | 23 m | 11 m | 8 m |

`zoom` doubles the target pixels versus the webcam (reliable range ~23 m); `wide` is poor for search
(~8 m). Per-frame recall only: the tracker can lock from fewer hits.
