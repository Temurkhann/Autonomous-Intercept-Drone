#!/usr/bin/env python3
"""Sparse target labels for a test video (one key frame every --step frames; boxes are interpolated).

Run with an OpenCV that has a GUI (host venv: ~/.venvs/labeltool/bin/python):
  label_video.py ~/Videos/DroneTest1.mp4 [--step 15] [--out labels/DroneTest1.json]

Mouse: drag a box around the target (drag again to redo).
Keys:  Enter/Space  save the box, next key frame
       n            target NOT visible / not in frame (negative label)
       u            unsure: key frame is ignored by the evaluation
       p            copy the previous key frame's box (then Enter), nudge by drawing a new one
       b            back one key frame
       [ ]          jump -/+ 1 video frame to check the exact target position, Backspace returns
       q / Esc      save and quit (rerun the same command to resume at the first unlabelled key frame)

JSON: {"video", "fps", "n_frames", "width", "height", "step",
       "keys": {"<frame>": [x, y, w, h] | null | "unsure"}}   (x, y = top-left, video pixels)
"""
import argparse
import json
import os

import cv2


def load(path, video, step):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"video": os.path.basename(video), "step": step, "keys": {}}


def save(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--step", type=int, default=15, help="key frame spacing in frames (15 = 0.5 s at 30 fps)")
    ap.add_argument("--out")
    ap.add_argument("--view-h", type=int, default=900, help="display height in px")
    a = ap.parse_args()

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labels",
                                os.path.splitext(os.path.basename(a.video))[0] + ".json")
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    data = load(out, a.video, a.step)
    data.update(fps=cap.get(cv2.CAP_PROP_FPS), n_frames=n, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    step = data["step"]          # an existing file keeps its step
    keys = data["keys"]
    idx_list = sorted(set(range(0, n, step)) | {n - 1})
    pos = next((i for i, k in enumerate(idx_list) if str(k) not in keys), len(idx_list) - 1)

    scale = a.view_h / data["height"]
    win = "label"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    state = {"p0": None, "p1": None, "drag": False}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            state.update(p0=(x, y), p1=(x, y), drag=True)
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["p1"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and state["drag"]:
            state.update(p1=(x, y), drag=False)

    cv2.setMouseCallback(win, on_mouse)

    def read(fr):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        return img if ok else None

    def box_state():
        if state["p0"] is None:
            return None
        x0, y0 = state["p0"]; x1, y1 = state["p1"]
        x, y, w, h = min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)
        return [x / scale, y / scale, w / scale, h / scale]

    offset = 0
    prev_box = None
    while 0 <= pos < len(idx_list):
        fr = min(n - 1, max(0, idx_list[pos] + offset))
        img = read(fr)
        if img is None:
            pos += 1
            continue
        view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if offset == 0 and state["p0"] is None:
            cur = keys.get(str(fr))
            if isinstance(cur, list):
                x, y, w, h = [v * scale for v in cur]
                state.update(p0=(int(x), int(y)), p1=(int(x + w), int(y + h)))
        while True:
            disp = view.copy()
            if state["p0"] is not None:
                cv2.rectangle(disp, state["p0"], state["p1"], (0, 255, 0), 1)
            cur = keys.get(str(fr), "-")
            done = sum(str(k) in keys for k in idx_list)
            cv2.putText(disp, f"frame {fr}/{n}  t={fr / data['fps']:.2f}s  key {pos + 1}/{len(idx_list)}  "
                        f"labelled {done}  now: {cur if not isinstance(cur, list) else 'box'}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            cv2.imshow(win, disp)
            k = cv2.waitKey(30) & 0xFF
            if k == 255:
                continue
            if offset != 0:                       # inspection mode: only [ ] and Backspace
                if k == ord("["): offset -= 1
                elif k == ord("]"): offset += 1
                elif k in (8, 127): offset = 0
                elif k in (ord("q"), 27):
                    save(out, data); return
                break
            if k in (13, 32):
                b = box_state()
                if b is None or b[2] < 1 or b[3] < 1:
                    continue
                keys[str(fr)] = [round(v, 1) for v in b]
                prev_box = keys[str(fr)]
            elif k == ord("n"):
                keys[str(fr)] = None
            elif k == ord("u"):
                keys[str(fr)] = "unsure"
            elif k == ord("p") and prev_box:
                x, y, w, h = [v * scale for v in prev_box]
                state.update(p0=(int(x), int(y)), p1=(int(x + w), int(y + h)))
                continue
            elif k == ord("b"):
                pos = max(0, pos - 1)
                state.update(p0=None, p1=None)
                break
            elif k == ord("["): offset -= 1; break
            elif k == ord("]"): offset += 1; break
            elif k in (ord("q"), 27):
                save(out, data); return
            else:
                continue
            save(out, data)
            pos += 1
            state.update(p0=None, p1=None)
            break
    save(out, data)
    print("saved", out, "key frames:", len(keys))


if __name__ == "__main__":
    main()
