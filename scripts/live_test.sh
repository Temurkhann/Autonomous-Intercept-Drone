#!/usr/bin/env bash
# Live webcam detector test with a separate monitor window opened together with the run.
# Usage: scripts/live_test.sh [seconds=90] [extra ros2 launch args, e.g. det_max_box_frac:=0]
# Runs inside the pursuit-dev container (docker/dev.sh up first); the run folder is printed at the end.
set -euo pipefail
SECS="${1:-90}"; shift || true
docker exec pursuit-dev pkill -f live_monitor.py 2>/dev/null || true
docker exec pursuit-dev /home/dev/ros2_ws/src/scripts/live_inner.sh "$SECS" "$@"
R=$(ls -t "$(dirname "$0")/../logs/runs" | grep -v latest | head -1)
echo "run: logs/runs/$R"
python3 "$(dirname "$0")/analyze_detector_run.py" "$(dirname "$0")/../logs/runs/$R" | tail -15
