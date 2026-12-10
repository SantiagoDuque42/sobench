#!/usr/bin/env bash
# VisDrone2019-DET version of the benchmark. Downloads ~2 GB (Ultralytics mirror
# of the official zips), converts to COCO keeping the video-clip id, then runs
# scripts/run_benchmark.sh. Usage: DATA=/data/visdrone GPU=0 bash scripts/run_visdrone.sh
set -euo pipefail
DATA=${DATA:?set DATA}; mkdir -p "$DATA"; export DATA=$(cd "$DATA" && pwd)
URL=https://github.com/ultralytics/assets/releases/download/v0.0.0
for s in train val test-dev; do
  d=VisDrone2019-DET-$s
  [ -d "$DATA/$d" ] || { curl -L -o "$DATA/$d.zip" "$URL/$d.zip" && unzip -q "$DATA/$d.zip" -d "$DATA" && rm "$DATA/$d.zip"; }
  [ -f "$DATA/coco/$s.json" ] || sobench convert "$DATA/$d" --prefix "$d/images/" --out "$DATA/coco/$s.json"
done
export IMG_ROOT=$DATA
export ANNS="$DATA/coco/train.json $DATA/coco/val.json $DATA/coco/test-dev.json"
export E0_MAP='{"person":"pedestrian","bicycle":"bicycle","car":"car","motorcycle":"motor","bus":"bus","truck":"truck"}'
export OUT=${OUT:-results_visdrone}
exec bash "$(dirname "$0")/run_benchmark.sh"
