#!/usr/bin/env python3
"""Mission status -> Telegram, ONE message that is edited as the run goes on.

Tails <run_dir>/mission_events.log, detector_events.log and the last row of
mission_telemetry.csv (the files bringup.launch.py writes) and keeps a single Telegram
message up to date: start time, current status line, then the timeline of key events up to
the latest one. Separate process, stdlib only: a slow or missing network never touches the
guidance / detector nodes. No credentials -> exits quietly.

Credentials (never commit them): env TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID, or a file of
KEY=VALUE lines at $TELEGRAM_ENV_FILE (default ~/.config/uav_telegram.env).

Usage: telegram_status.py --run-dir <dir> [--guidance png] [--edit-period 4]
"""
import argparse
import csv
import html
import json
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

MAX_CHARS = 3800          # Telegram limit is 4096; keep a margin for the header/status
LINE_RE = re.compile(r"^\[(\d\d:\d\d:\d\d)\.\d+\]\s+\[T\+\s*([\d.]+)s\]\s*(?:\[\s*(\w+)\]\s*)?(.*)$")
TRANS_RE = re.compile(r"^(\w+) -> (\w+)")


def load_credentials():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat = os.environ.get("TELEGRAM_CHAT_ID", "")
    path = os.path.expanduser(os.environ.get("TELEGRAM_ENV_FILE", "~/.config/uav_telegram.env"))
    if (not token or not chat) and os.path.isfile(path):
        with open(path) as f:
            for raw in f:
                k, _, v = raw.strip().partition("=")
                if k == "TELEGRAM_BOT_TOKEN" and not token:
                    token = v.strip().strip("'\"")
                elif k == "TELEGRAM_CHAT_ID" and not chat:
                    chat = v.strip().strip("'\"")
    return token, chat


class Tail:
    """New complete lines of a file that may not exist yet."""

    def __init__(self, path):
        self.path, self.pos, self.buf = path, 0, ""

    def read(self):
        try:
            with open(self.path, "r", errors="replace") as f:
                f.seek(self.pos)
                data = f.read()
                self.pos = f.tell()
        except OSError:
            return []
        self.buf += data
        *lines, self.buf = self.buf.split("\n")
        return [ln for ln in lines if ln.strip()]


def last_csv_row(path):
    """(header, last row) of the telemetry CSV without reading the whole file."""
    try:
        with open(path, "rb") as f:
            header = f.readline().decode(errors="replace").strip().split(",")
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096))
            tail = f.read().decode(errors="replace").strip().split("\n")
        row = tail[-1].split(",")
        if len(row) == len(header) and row[0] != header[0]:
            return dict(zip(header, row))
    except OSError:
        pass
    return None


class Telegram:
    def __init__(self, token, chat):
        self.base = f"https://api.telegram.org/bot{token}/"
        self.chat, self.msg_id, self.last_text = chat, None, ""
        self.retry_at = 0.0

    def _call(self, method, **params):
        data = urllib.parse.urlencode(params).encode()
        req = urllib.request.Request(self.base + method, data=data)
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            try:
                body = json.load(e)
            except Exception:
                body = {}
            wait = body.get("parameters", {}).get("retry_after", 0)
            if e.code == 429 and wait:
                self.retry_at = time.time() + wait + 1
            desc = str(body.get("description", ""))
            if "not modified" in desc:
                return {"ok": True}
            if method == "editMessageText" and "not found" in desc:
                self.msg_id = None            # message was deleted: the next push sends a new one
            print(f"[telegram] {method}: HTTP {e.code} {body.get('description', '')}", file=sys.stderr)
        except Exception as e:  # network down: try again on the next tick
            print(f"[telegram] {method}: {e}", file=sys.stderr)
        return None

    def push(self, text):
        if text == self.last_text or time.time() < self.retry_at:
            return
        common = dict(chat_id=self.chat, text=text, parse_mode="HTML", disable_web_page_preview="true")
        if self.msg_id is None:
            r = self._call("sendMessage", **common)
            if r and r.get("ok"):
                self.msg_id = r["result"]["message_id"]
                self.last_text = text
        else:
            r = self._call("editMessageText", message_id=self.msg_id, **common)
            if r and r.get("ok"):
                self.last_text = text


class Report:
    def __init__(self, run_dir, guidance):
        self.run_dir, self.guidance = run_dir, guidance
        self.started = datetime.now()
        self.timeline = []                 # (clock, text)
        self.guid_state = "-"
        self.det_state = "NONE"
        self.locks = self.lost = self.rejected = 0
        self.finished = ""
        self.tel = None

    def add(self, clock, text, limit=150):
        text = text.strip()
        self.timeline.append((clock, text if len(text) <= limit else text[:limit - 1] + "…"))

    def mission_line(self, line):
        m = LINE_RE.match(line)
        if not m:
            return
        clock, _, state, msg = m.groups()
        if state:
            self.guid_state = state
        if msg.startswith("detector:"):          # the detector log covers these
            return
        if "guidance node started" in msg:
            self.add(clock, f"[{state}] guidance node ishga tushdi ({self.guidance})")
        elif "guidance node stopped" in msg:
            self.finished = clock
            self.add(clock, f"[{state}] {msg}", 300)
        else:
            self.add(clock, f"[{state}] {msg}", 300 if re.search(r"summary|contact|miss|hit", msg, re.I) else 150)

    def detector_line(self, line):
        m = LINE_RE.match(line)
        if not m:
            return
        clock, _, _, msg = m.groups()
        t = TRANS_RE.match(msg)
        if not t:
            if "detector node started" in msg:
                self.add(clock, "detector ishga tushdi")
            elif re.search(r"loaded|lock|lost|confirmed", msg, re.I) and "warm-up" not in msg:
                self.add(clock, f"det: {msg}")
            return
        old, new = t.groups()
        self.det_state = new
        if new == "CANDIDATE" and old in ("NONE", "SEARCH"):
            return
        if old == "CANDIDATE" and new == "NONE":
            self.rejected += 1
            return
        if new == "TRACKING":
            self.locks += 1
            self.add(clock, f"🎯 nishon lock ({old} -> TRACKING)")
        elif new == "LOST":
            self.lost += 1
            self.add(clock, "⚠️ nishon yo'qoldi (TRACKING -> LOST)")
        elif new == "SEARCH":
            self.add(clock, "🔎 qayta qidiruv (LOST -> SEARCH)")
        else:
            self.add(clock, f"det: {old} -> {new}")

    def status_block(self):
        lines = [f"Guidance: <b>{html.escape(self.guid_state)}</b>   Detektor: <b>{html.escape(self.det_state)}</b>"]
        t = self.tel
        if t:
            def g(k, fmt="{:.1f}"):
                try:
                    v = float(t[k])
                except (KeyError, ValueError):
                    return "?"
                return "—" if v < 0 and k in ("target_dist_m", "range_est_m") else fmt.format(v)
            lines.append(f"T+{g('t_s', '{:.0f}')}s  alt {g('alt_m')} m  tezlik {g('speed_mps')} m/s")
            dist = g("target_dist_m")
            rng = g("range_est_m")
            lines.append(f"nishongacha: {dist} m (det: {rng} m)  lock_score {g('det_score', '{:.2f}')}")
        lines.append(f"lock: {self.locks}  yo'qolish: {self.lost}  rad etilgan kandidat: {self.rejected}")
        return "\n".join(lines)

    def render(self):
        head = (f"🛩 <b>Intercept run</b> <code>{html.escape(os.path.basename(self.run_dir.rstrip('/')))}</code>\n"
                f"Boshlandi: {self.started:%Y-%m-%d %H:%M:%S}   Hozir: {datetime.now():%H:%M:%S}\n")
        if self.finished:
            head += f"✅ <b>Tugadi</b> {self.finished}\n"
        head += "\n" + self.status_block() + "\n\n"
        items = [f"{c} {html.escape(x)}" for c, x in self.timeline]
        body = "\n".join(items)
        if len(head) + len(body) > MAX_CHARS:   # keep the first 3 and the newest, drop the middle
            keep_head, tail = items[:3], []
            used = len(head) + sum(len(x) + 1 for x in keep_head) + 60
            for x in reversed(items[3:]):
                if used + len(x) + 1 > MAX_CHARS:
                    break
                tail.append(x)
                used += len(x) + 1
            tail.reverse()
            dropped = len(items) - len(keep_head) - len(tail)
            body = "\n".join(keep_head + [f"… {dropped} ta oraliq hodisa qisqartirildi …"] + tail)
        return head + body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--guidance", default="")
    ap.add_argument("--edit-period", type=float, default=4.0, help="min seconds between message edits")
    args, _ = ap.parse_known_args()   # ros2 launch may append --ros-args

    token, chat = load_credentials()
    if not token or not chat:
        print("[telegram] no TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID: status messages disabled", file=sys.stderr)
        return
    tg = Telegram(token, chat)
    rep = Report(args.run_dir, args.guidance)
    mission = Tail(os.path.join(args.run_dir, "mission_events.log"))
    detector = Tail(os.path.join(args.run_dir, "detector_events.log"))
    telem = os.path.join(args.run_dir, "mission_telemetry.csv")

    stop = []
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.append(1))

    last_push = 0.0
    while not stop:
        # merge both logs by their clock so the timeline stays in time order
        new = [(ln[:14], "m", ln) for ln in mission.read()] + [(ln[:14], "d", ln) for ln in detector.read()]
        for _, kind, ln in sorted(new, key=lambda x: x[0]):
            (rep.mission_line if kind == "m" else rep.detector_line)(ln)
        rep.tel = last_csv_row(telem) or rep.tel
        if time.time() - last_push >= args.edit_period:
            tg.push(rep.render())
            last_push = time.time()
        time.sleep(0.5)

    if not rep.finished:
        rep.add(datetime.now().strftime("%H:%M:%S"), "⏹ launch to'xtatildi")
    rep.finished = rep.finished or datetime.now().strftime("%H:%M:%S")
    tg.retry_at = 0.0
    tg.push(rep.render())


if __name__ == "__main__":
    main()
