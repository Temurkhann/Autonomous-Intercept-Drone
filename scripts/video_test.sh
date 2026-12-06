#!/usr/bin/env bash
# Play video files through the full detector stack as the camera (monitor window opens with each run).
# Usage: scripts/video_test.sh VIDEO [VIDEO ...] [-- extra launch args, e.g. det_init_thresh:=0.6]
# Videos are copied into the pursuit-dev container (/tmp/videos); one run per video, length = video + 4 s.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
vids=(); while [[ $# -gt 0 && "$1" != "--" ]]; do vids+=("$1"); shift; done; [[ "${1:-}" == "--" ]] && shift
docker exec pursuit-dev mkdir -p /tmp/videos
for v in "${vids[@]}"; do
    b="$(basename "$v")"
    docker cp "$v" "pursuit-dev:/tmp/videos/$b"
    secs=$(python3 -c "import subprocess,sys;print(int(float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',sys.argv[1]]))+4.5))" "$v")
    echo "=== $b (${secs}s)"
    "$HERE/live_test.sh" "$secs" "camera_source:=/tmp/videos/$b" "$@" 2>&1 | grep -E "^run" || true
done
