#!/usr/bin/env python3
"""Compare detector stability metrics of one or more runs.

Usage:
  analyze_detector_run.py RUN_DIR [RUN_DIR ...]

RUN_DIR is a bringup run folder (~/ros2_ws/logs/runs/<stamp>) holding
detector_frames.csv. The first run is treated as the baseline.

Metrics (from the per-frame status column):
  locked_pct        share of frames with status LOCKED
  locks / losses    LOCKED segments started / ended (per minute in brackets)
  lock_med/max_s    duration of LOCKED segments
  false_losses      losses where the target was detected again (CANDIDATE or
                    LOCKED) within --false-loss-s seconds
  relock_med_s      loss -> next LOCKED frame
  fps, frame_p95_ms camera rate and per-frame processing time
"""
import argparse
import csv
import os
import statistics


def pct(values, q):
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def analyze(run_dir, false_loss_s):
    with open(os.path.join(run_dir, "detector_frames.csv")) as f:
        rows = list(csv.DictReader(f))
    t = [float(r["t_s"]) for r in rows]
    # LOST (Kalman tracker) also publishes a bbox, so it counts as locked
    status = ["LOCKED" if r["status"] == "LOST" else r["status"] for r in rows]
    duration = t[-1] - t[0]

    segments = []      # (start, end) of LOCKED runs
    losses = []        # index of first frame after a LOCKED run
    start = None
    for i, s in enumerate(status):
        if s == "LOCKED" and start is None:
            start = i
        elif s != "LOCKED" and start is not None:
            segments.append((t[start], t[i]))
            losses.append(i)
            start = None
    if start is not None:
        segments.append((t[start], t[-1]))

    false_losses, relock = 0, []
    for i in losses:
        refound = next((j for j in range(i, len(rows)) if status[j] in ("CANDIDATE", "LOCKED")), None)
        if refound is not None and t[refound] - t[i] <= false_loss_s:
            false_losses += 1
        relocked = next((j for j in range(i, len(rows)) if status[j] == "LOCKED"), None)
        if relocked is not None:
            relock.append(t[relocked] - t[i])

    dt = [b - a for a, b in zip(t, t[1:])]
    lock_s = [b - a for a, b in segments]
    per_min = 60.0 / duration
    return {
        "run": os.path.basename(os.path.normpath(run_dir)),
        "duration_s": duration,
        "locked_pct": 100.0 * status.count("LOCKED") / len(rows),
        # Kalman tracker only: frames with a detection matched to the track
        "matched_pct": (100.0 * sum(r["det"] == "1" and r["state"] != "NONE" for r in rows) / len(rows)
                        if "det" in rows[0] else float("nan")),
        "locks": len(segments),
        "locks_min": len(segments) * per_min,
        "losses": len(losses),
        "losses_min": len(losses) * per_min,
        "lock_med_s": statistics.median(lock_s) if lock_s else float("nan"),
        "lock_max_s": max(lock_s) if lock_s else float("nan"),
        "false_losses": false_losses,
        "false_pct": 100.0 * false_losses / len(losses) if losses else float("nan"),
        "relock_med_s": statistics.median(relock) if relock else float("nan"),
        "fps": 1.0 / statistics.median(dt),
        "frame_p95_ms": pct([float(r["total_ms"]) for r in rows], 0.95),
    }


ROWS = [
    ("duration_s", "run length, s", "{:.0f}"),
    ("locked_pct", "bbox published (LOCKED+LOST), %", "{:.1f}"),
    ("matched_pct", "detection matched, %", "{:.1f}"),
    ("locks", "locks", "{:d}"),
    ("locks_min", "locks / min", "{:.1f}"),
    ("losses", "losses", "{:d}"),
    ("losses_min", "losses / min", "{:.1f}"),
    ("lock_med_s", "lock median, s", "{:.2f}"),
    ("lock_max_s", "lock max, s", "{:.2f}"),
    ("false_losses", "false losses", "{:d}"),
    ("false_pct", "false losses, % of losses", "{:.0f}"),
    ("relock_med_s", "relock median, s", "{:.2f}"),
    ("fps", "FPS (median)", "{:.1f}"),
    ("frame_p95_ms", "frame time p95, ms", "{:.1f}"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--false-loss-s", type=float, default=0.2)
    args = ap.parse_args()

    results = [analyze(r, args.false_loss_s) for r in args.runs]
    print("| metric | " + " | ".join(r["run"] for r in results) + " |")
    print("|---|" + "---|" * len(results))
    for key, label, fmt in ROWS:
        print(f"| {label} | " + " | ".join(fmt.format(r[key]) for r in results) + " |")


if __name__ == "__main__":
    main()
