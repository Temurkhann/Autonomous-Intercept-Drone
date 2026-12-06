#!/usr/bin/env python3
"""Per-run detector model report + cumulative history (aerial_s_v1 vs the old YOLO, run after run).

    python3 model_report.py RUN_DIR [--truth CSV] [--history CSV] [--note TEXT]
    python3 model_report.py ~/ros2_ws/logs/runs/latest

Reads RUN_DIR/detector_frames.csv + detector_events.log (and, with --truth, a labelled box CSV with
columns stamp, visible, x0, y0, x1, y1 per camera frame), writes RUN_DIR/model_report.json and appends
one row to the history CSV (default: <logs>/model_eval/history.csv, <logs> = two levels above RUN_DIR).
Standard library only (container python has a broken numpy/cv2).

Report:
  speed       processed fps, detector ms p50/p95/max per frame, total ms p50/p95
  detection   share of frames with a model detection matched (src 1), LightTrack bridge (src 2), none
  track       LOCKED share, track losses (TRACKING/LOST -> SEARCH/NONE), re-acquisitions, first lock time
  classes     non-target detections per class (bird / helicopter / airplane) and frames with any
  truth       (--truth) TP / FP / FN, precision, recall overall and per true target size bin;
              weaknesses: recall of targets < 10 px, FP count, frames lost while visible
"""
import argparse
import bisect
import csv
import json
import os
import re
from collections import Counter

SIZE_BINS = [(0, 6), (6, 10), (10, 20), (20, 48), (48, 1e9)]


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 2)


def ratio(a, b):
    return round(a / b, 4) if b else None


def is_hit(det, gt):
    """Overlap, or centre within 2 true sizes + 3 px."""
    dx, dy, dw, dh = det
    gx0, gy0, gx1, gy1 = gt
    ix = max(0.0, min(dx + dw, gx1) - max(dx, gx0))
    iy = max(0.0, min(dy + dh, gy1) - max(dy, gy0))
    if ix * iy > 0:
        return True
    cx, cy = dx + dw / 2, dy + dh / 2
    gcx, gcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
    size = max(gx1 - gx0, gy1 - gy0)
    return ((cx - gcx) ** 2 + (cy - gcy) ** 2) ** 0.5 <= 2 * size + 3


def model_info(events_path):
    info = {"backend": None, "model": None, "provider": None, "output": None}
    if not os.path.exists(events_path):
        return info
    for line in open(events_path, errors="replace"):
        m = re.search(r"detector_backend=(\S+)", line)
        if m:
            info["backend"] = m.group(1)
        m = re.search(r"(AerialDetector|YOLO) loaded: (\S+) \| provider=(\S+)", line)
        if m:
            info["model"] = os.path.basename(m.group(2))
            info["provider"] = m.group(3)
        m = re.search(r"output=(\S+)", line)
        if m and "AerialDetector loaded" in line:
            info["output"] = m.group(1)
    return info


def frame_stats(rows):
    n = len(rows)
    stamps = [float(r["img_stamp"]) for r in rows if r.get("img_stamp")]
    dur = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
    det_ms = [float(r["yolo_ms"]) for r in rows if r["yolo_ms"]]
    tot_ms = [float(r["total_ms"]) for r in rows if r["total_ms"]]
    src = Counter(r["src"] for r in rows)
    status = Counter(r["status"] for r in rows)
    states = [r["state"] for r in rows]
    losses = reacq = 0
    first_lock = None
    for i in range(1, n):
        a, b = states[i - 1], states[i]
        if a in ("TRACKING", "LOST") and b in ("SEARCH", "NONE"):
            losses += 1
        if a in ("SEARCH", "NONE", "CANDIDATE") and b == "TRACKING":
            reacq += 1
    for r in rows:
        if r["status"] == "LOCKED":
            first_lock = round(float(r["t_s"]), 2)
            break
    other = Counter()
    other_frames = 0
    if rows and "n_other" in rows[0]:
        for r in rows:
            if int(r["n_other"] or 0) > 0:
                other_frames += 1
                other[r["other_cls"]] += 1
    return {
        "frames": n,
        "duration_s": round(dur, 1),
        "fps": round(n / dur, 1) if dur > 0 else None,
        "det_ms_p50": pct(det_ms, 0.5), "det_ms_p95": pct(det_ms, 0.95),
        "det_ms_max": round(max(det_ms), 1) if det_ms else None,
        "total_ms_p50": pct(tot_ms, 0.5), "total_ms_p95": pct(tot_ms, 0.95),
        "model_det_rate": ratio(src["1"], n),
        "lighttrack_rate": ratio(src["2"], n),
        "no_obs_rate": ratio(src["0"], n),
        "locked_rate": ratio(status["LOCKED"], n),
        "track_losses": losses,
        "reacquisitions": reacq,
        "first_lock_t_s": first_lock,
        "other_class_frames": other_frames,
        # strongest non-target class per frame (class id -> frames)
        "other_class_hist": dict(other),
    }


VERDICTS = ("DRONE", "NOANIQ", "DRONE EMAS")


def score_stats(dets_path):
    """drone_pct histogram (10 bins) and verdict counts from detector_dets.csv (aerial backend):
    over all detections and over the ones the tracker matched."""
    rows = list(csv.DictReader(open(dets_path)))
    rows = [r for r in rows if r.get("verdict")]
    def summarise(sel):
        hist = [0] * 10
        for r in sel:
            hist[min(9, max(0, int(float(r["drone_pct"]) // 10)))] += 1
        v = Counter(r["verdict"] for r in sel)
        p = sorted(float(r["drone_pct"]) for r in sel)
        return {"n": len(sel),
                "drone_pct_hist": {f"{10 * i}-{10 * i + 10}": hist[i] for i in range(10)},
                "verdicts": {k: v.get(k, 0) for k in VERDICTS},
                "drone_pct_p50": round(p[len(p) // 2], 1) if p else None}
    return {"all": summarise(rows), "matched": summarise([r for r in rows if r["matched"] == "1"])}


def truth_stats(rows, truth_path):
    gt = list(csv.DictReader(open(truth_path)))
    gts = [float(r["stamp"]) for r in gt]
    c = Counter()
    by_size = {f"{lo:g}-{hi:g}" if hi < 1e8 else f"{lo:g}+": Counter() for lo, hi in SIZE_BINS}
    unmatched = 0
    for r in rows:
        s = float(r["img_stamp"])
        i = bisect.bisect_left(gts, s)
        cand = [j for j in (i - 1, i) if 0 <= j < len(gts)]
        if not cand:
            unmatched += 1
            continue
        j = min(cand, key=lambda k: abs(gts[k] - s))
        if abs(gts[j] - s) > 0.002:
            unmatched += 1
            continue
        g = gt[j]
        vis = g["visible"] == "1"
        gbox = tuple(float(g[k]) for k in ("x0", "y0", "x1", "y1")) if vis else None
        w = int(r["det_w"])
        key = None
        if vis:
            size = max(gbox[2] - gbox[0], gbox[3] - gbox[1])
            for (lo, hi), k in zip(SIZE_BINS, by_size):
                if lo <= size < hi:
                    key = k
        if w > 0:
            hit = vis and is_hit((int(r["det_x"]), int(r["det_y"]), w, int(r["det_h"])), gbox)
            c["TP" if hit else "FP"] += 1
            if key:
                by_size[key]["TP" if hit else "FP"] += 1
        elif vis:
            c["FN"] += 1
            by_size[key]["FN"] += 1
        else:
            c["TN"] += 1
    out = {"TP": c["TP"], "FP": c["FP"], "FN": c["FN"], "TN": c["TN"], "unmatched_frames": unmatched,
           "precision": ratio(c["TP"], c["TP"] + c["FP"]), "recall": ratio(c["TP"], c["TP"] + c["FN"]),
           "recall_by_size_px": {k: ratio(v["TP"], v["TP"] + v["FN"]) for k, v in by_size.items()},
           "visible_by_size_px": {k: v["TP"] + v["FN"] for k, v in by_size.items()}}
    small = [by_size[k] for k in list(by_size)[:2]]
    tp = sum(v["TP"] for v in small)
    out["recall_lt10px"] = ratio(tp, tp + sum(v["FN"] for v in small))
    return out


def weaknesses(rep):
    """Short human-readable list of what went wrong in this run."""
    w = []
    f, t = rep["frames"], rep.get("truth") or {}
    if f.get("det_ms_p95") and f["det_ms_p95"] > 16:
        w.append(f"detector p95 {f['det_ms_p95']} ms > 16 ms (60 fps budget)")
    if f.get("track_losses"):
        w.append(f"{f['track_losses']} track loss(es)")
    if t.get("recall_lt10px") is not None and t["recall_lt10px"] < 0.5:
        w.append(f"targets < 10 px: recall {t['recall_lt10px']}")
    if t.get("FP"):
        w.append(f"{t['FP']} false-match frames (precision {t['precision']})")
    if f.get("other_class_frames"):
        w.append(f"non-target classes in {f['other_class_frames']} frames {f['other_class_hist']}")
    return w


HISTORY_COLS = ["run", "truth", "note", "backend", "model", "provider", "frames", "fps", "det_ms_p50",
                "det_ms_p95", "total_ms_p95", "model_det_rate", "lighttrack_rate", "locked_rate",
                "track_losses", "reacquisitions", "first_lock_t_s", "other_class_frames", "precision",
                "recall", "recall_lt10px", "FP", "FN",
                "dets", "v_drone", "v_noaniq", "v_drone_emas", "matched_drone_pct_p50", "weaknesses"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--truth", help="labelled box CSV: stamp, visible, x0, y0, x1, y1")
    ap.add_argument("--history")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    run_dir = os.path.realpath(a.run_dir)
    rows = list(csv.DictReader(open(os.path.join(run_dir, "detector_frames.csv"))))
    if not rows:
        print("no frames in", run_dir)
        return 1

    rep = {"run": os.path.basename(run_dir), "note": a.note}
    rep.update(model_info(os.path.join(run_dir, "detector_events.log")))
    rep["frames"] = frame_stats(rows)
    dets_path = os.path.join(run_dir, "detector_dets.csv")
    if os.path.exists(dets_path):
        rep["scores"] = score_stats(dets_path)
    if a.truth:
        rep["truth_file"] = os.path.realpath(a.truth)
        rep["truth"] = truth_stats(rows, a.truth)
    rep["weaknesses"] = weaknesses(rep)

    with open(os.path.join(run_dir, "model_report.json"), "w") as f:
        json.dump(rep, f, indent=1)

    hist = a.history or os.path.join(os.path.dirname(os.path.dirname(run_dir)), "model_eval", "history.csv")
    os.makedirs(os.path.dirname(hist), exist_ok=True)
    flat = {"run": rep["run"], "truth": rep.get("truth_file"), "note": a.note, "backend": rep["backend"],
            "model": rep["model"], "provider": rep["provider"]}
    flat.update({k: v for k, v in rep["frames"].items() if k in HISTORY_COLS})
    flat.update({k: v for k, v in (rep.get("truth") or {}).items() if k in HISTORY_COLS})
    flat["weaknesses"] = "; ".join(rep["weaknesses"])
    sc = rep.get("scores")
    if sc:
        flat.update({"dets": sc["all"]["n"], "v_drone": sc["all"]["verdicts"]["DRONE"],
                     "v_noaniq": sc["all"]["verdicts"]["NOANIQ"], "v_drone_emas": sc["all"]["verdicts"]["DRONE EMAS"],
                     "matched_drone_pct_p50": sc["matched"]["drone_pct_p50"]})
    # history.csv written by an older version has other columns: rewrite its rows under the current header
    # (missing columns empty) so one file keeps the whole history
    if os.path.exists(hist):
        with open(hist, newline="") as f:
            old = list(csv.DictReader(f))
            header_ok = bool(old) and list(old[0].keys()) == HISTORY_COLS
        if old and not header_ok:
            tmp = hist + ".tmp"
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=HISTORY_COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows(old)
            os.replace(tmp, hist)
    new = not os.path.exists(hist)
    with open(hist, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(flat)

    fr, tr = rep["frames"], rep.get("truth") or {}
    print(f"[model_report] {rep['run']} backend={rep['backend']} model={rep['model']} provider={rep['provider']}")
    print(f"  fps {fr['fps']}  det ms p50/p95 {fr['det_ms_p50']}/{fr['det_ms_p95']}  locked {fr['locked_rate']}"
          f"  losses {fr['track_losses']}")
    if tr:
        print(f"  precision {tr['precision']}  recall {tr['recall']}  recall<10px {tr['recall_lt10px']}"
              f"  by size {tr['recall_by_size_px']}")
    if sc:
        print(f"  verdicts (all {sc['all']['n']} dets) {sc['all']['verdicts']}  matched drone_pct p50 "
              f"{sc['matched']['drone_pct_p50']}  hist {list(sc['all']['drone_pct_hist'].values())}")
    for x in rep["weaknesses"]:
        print("  - " + x)
    print(f"  -> {os.path.join(run_dir, 'model_report.json')}, {hist}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
