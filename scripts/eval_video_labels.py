#!/usr/bin/env python3
"""Score detector runs on a labelled test video (labels from label_video.py). Standard library only.

  eval_video_labels.py LABELS.json RUN_DIR [RUN_DIR ...] [--md]

Several RUN_DIRs of the same config (repeat runs) are pooled: the table shows mean and min..max over runs,
so a change smaller than the run-to-run spread is visible as noise instead of a win.

Ground truth per video frame: boxes are interpolated linearly between two box key frames; between two
"not visible" key frames the target is absent; anything touching an "unsure" key frame or a box<->absent
transition is ignored (no label).
Run frame -> video time: img_stamp - first img_stamp + offset; the offset (|.| <= --max-offset s) is
chosen per run to maximise true positives, because the first processed frame is not exactly video frame 0.
The detector starts late behind the camera node: DroneTest6 runs began ~82 video frames (~2.7 s) in, so the
default search range is 4 s. Check the "time offset" row (expected: a few seconds, similar for repeat runs);
a very different offset on one run of a config means the match locked onto the wrong place.
If the target is visible nearly all the time the search is unreliable (it may sit at the range edge): measure the
offset another way (match the node's raw det boxes to an offline model run: video frame - node frame) and pass --offset.
Detector output = the published box (status LOCKED/LOST, w > 0), as the guidance sees it.
Hit = box overlaps the true box, or centre within 2 true sizes + 3 px (as model_report.py).

Metrics (frames with a label only):
  recall        visible frames with a hit / visible frames          (lock quality when it matters)
  precision     hits / published boxes                              (false-lock share, any frame)
  fp_per_min    published boxes not on the target, per minute       (absent + visible-but-wrong)
  fp_absent_pct frames with a published box while the target is absent, %
  lock_delay_s  first visible label -> first hit
  drops         hit runs ended while the target stays visible (true losses), per minute
  gap_med_s     median length of those gaps
  covered       share of the run's frames that have a label
"""
import argparse
import bisect
import csv
import json
import os
import statistics


def hit(det, gt):
    dx, dy, dw, dh = det
    gx, gy, gw, gh = gt
    ix = max(0.0, min(dx + dw, gx + gw) - max(dx, gx))
    iy = max(0.0, min(dy + dh, gy + gh) - max(dy, gy))
    if ix * iy > 0:
        return True
    cx, cy = dx + dw / 2, dy + dh / 2
    gcx, gcy = gx + gw / 2, gy + gh / 2
    return ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5 <= 2 * max(gw, gh) + 3


def truth_at(t, ks, kv, fps):
    """-> ('box', [x,y,w,h]) | ('absent', None) | ('skip', None) at video time t (s)."""
    f = t * fps
    i = bisect.bisect_right(ks, f)
    if i == 0 or i >= len(ks):
        return ("skip", None)
    a, b = kv[i - 1], kv[i]
    if a == "unsure" or b == "unsure":
        return ("skip", None)
    if a is None and b is None:
        return ("absent", None)
    if a is None or b is None:
        return ("skip", None)
    u = (f - ks[i - 1]) / (ks[i] - ks[i - 1])
    return ("box", [p + (q - p) * u for p, q in zip(a, b)])


def load_run(run_dir):
    with open(os.path.join(run_dir, "detector_frames.csv")) as f:
        rows = list(csv.DictReader(f))
    s0 = float(rows[0]["img_stamp"])
    out = []
    for r in rows:
        pub = r["status"] in ("LOCKED", "LOST") and float(r["w"]) > 0
        box = (float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])) if pub else None
        out.append((float(r["img_stamp"]) - s0, box))
    return out


def score(frames, labels, offset):
    fps = labels["fps"]
    keys = sorted((int(k), v) for k, v in labels["keys"].items())
    ks, kv = [k for k, _ in keys], [v for _, v in keys]
    c = dict(tp=0, fp_wrong=0, fp_absent=0, vis=0, absent=0, lab=0, pub=0)
    seq = []                        # per labelled frame: (t, visible, hit)
    for t, box in frames:
        kind, gt = truth_at(t + offset, ks, kv, fps)
        if kind == "skip":
            continue
        c["lab"] += 1
        c["pub"] += box is not None
        if kind == "box":
            c["vis"] += 1
            h = box is not None and hit(box, gt)
            c["tp"] += h
            c["fp_wrong"] += box is not None and not h
            seq.append((t, True, h))
        else:
            c["absent"] += 1
            c["fp_absent"] += box is not None
            seq.append((t, False, False))
    return c, seq


def analyze(run_dir, labels, max_off, fixed_off=None):
    frames = load_run(run_dir)
    best = None
    n = int(round(max_off / 0.033))
    offsets = [fixed_off] if fixed_off is not None else [k * 0.033 for k in range(-n, n + 1)]
    for off in offsets:
        c, seq = score(frames, labels, off)
        if best is None or c["tp"] > best[1]["tp"]:
            best = (off, c, seq)
    off, c, seq = best
    dur = frames[-1][0] - frames[0][0]
    vis = [s for s in seq if s[1]]
    first_vis = vis[0][0] if vis else None
    first_hit = next((t for t, v, h in vis if h), None)
    gaps, start, in_hit = [], None, False
    for t, v, h in seq:
        if not v:
            in_hit, start = False, None
            continue
        if h:
            if start is not None:
                gaps.append(t - start)
                start = None
            in_hit = True
        elif in_hit and start is None:
            start = t
    drops = len(gaps) + (1 if start is not None else 0)
    mins = dur / 60.0
    pub_total = c["tp"] + c["fp_wrong"] + c["fp_absent"]
    return {
        "run": os.path.basename(os.path.normpath(run_dir)), "offset_s": off,
        "recall": c["tp"] / c["vis"] if c["vis"] else float("nan"),
        "precision": c["tp"] / pub_total if pub_total else float("nan"),
        "fp_per_min": (c["fp_wrong"] + c["fp_absent"]) / mins,
        "fp_absent_pct": 100.0 * c["fp_absent"] / c["absent"] if c["absent"] else float("nan"),
        "lock_delay_s": first_hit - first_vis if first_hit is not None and first_vis is not None else float("nan"),
        "drops_per_min": drops / mins,
        "gap_med_s": statistics.median(gaps) if gaps else float("nan"),
        "covered": c["lab"] / len(frames),
        "vis_frames": c["vis"], "absent_frames": c["absent"],
    }


COLS = [("recall", "recall", "{:.3f}"), ("precision", "precision", "{:.3f}"),
        ("fp_per_min", "FP / min", "{:.1f}"), ("fp_absent_pct", "FP while absent, %", "{:.1f}"),
        ("lock_delay_s", "lock delay, s", "{:.2f}"), ("drops_per_min", "drops / min", "{:.1f}"),
        ("gap_med_s", "gap median, s", "{:.2f}"), ("covered", "labelled share", "{:.2f}"),
        ("offset_s", "time offset, s", "{:+.2f}")]


def fmt_stat(vals, f):
    vals = [v for v in vals if v == v]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f.format(vals[0])
    return f"{f.format(statistics.mean(vals))} ({f.format(min(vals))}..{f.format(max(vals))})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--max-offset", type=float, default=4.0, help="offset search range, s (default 4)")
    ap.add_argument("--offset", type=float, default=None,
                    help="fixed run->video offset, s (no search). Use when the target is visible almost all the time: "
                         "the search then cannot tell the offsets apart (DroneTest2: it picked -3..-4 s, true +0.73 s)")
    a = ap.parse_args()
    with open(a.labels) as f:
        labels = json.load(f)
    res = [analyze(r, labels, a.max_offset, a.offset) for r in a.runs]
    print(f"{labels['video']}: {len(res)} run(s), visible frames/run ~{res[0]['vis_frames']}, "
          f"absent ~{res[0]['absent_frames']}")
    print("| metric | " + " | ".join(r["run"] for r in res) + (" | mean (min..max) |" if len(res) > 1 else " |"))
    print("|---|" + "---|" * (len(res) + (1 if len(res) > 1 else 0)))
    for key, label, f in COLS:
        cells = [f.format(r[key]) for r in res]
        if len(res) > 1:
            cells.append(fmt_stat([r[key] for r in res], f))
        print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
