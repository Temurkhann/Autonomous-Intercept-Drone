#!/usr/bin/env bash
# Run one labelled video N times with one config and score the pooled runs against its labels.
# Usage: scripts/video_repeat.sh VIDEO N [-- extra launch args, e.g. reacq_weak_weight:=0.3]
# Labels: labels/<video name>.json (scripts/label_video.py). Runs are listed in logs/eval/<name>_<time>.txt.
# Compare configs by running this once per config, then: scripts/eval_video_labels.py LABELS $(cat A.txt B.txt)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
video="$1"; n="$2"; shift 2; [[ "${1:-}" == "--" ]] && shift
name="$(basename "${video%.*}")"
labels="$HERE/../labels/$name.json"
[[ -f "$labels" ]] || { echo "no labels: $labels (run scripts/label_video.py $video)"; exit 1; }
mkdir -p "$HERE/../logs/eval"
list="$HERE/../logs/eval/${name}_$(date +%Y%m%d_%H%M%S).txt"; : > "$list"
for i in $(seq "$n"); do
    "$HERE/video_test.sh" "$video" -- "$@" 2>&1 | sed -n 's/^run: //p' | sed "s#^#$HERE/../#" >> "$list"
done
echo "runs: $list"
python3 "$HERE/eval_video_labels.py" "$labels" $(cat "$list")
