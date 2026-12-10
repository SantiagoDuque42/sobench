#!/usr/bin/env bash
# CPU-only end-to-end check on the synthetic dataset (scripts/make_synthetic.py).
# Usage: bash scripts/smoke_test.sh SYNTH_DIR OUT_DIR   (~45 min on 4 CPU cores)
set -euo pipefail
SYN=$1; OUT=$2; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
IMG=$SYN/images; ANN=$SYN/annotations.json
sobench inspect "$ANN" | tee "$OUT/inspect.txt"
for m in video random; do
  sobench split "$ANN" --by $m --out "$OUT/split_$m" > /dev/null
  sobench leak --train "$OUT/split_$m/train.json" --test "$OUT/split_$m/test.json" --images "$IMG" --out "$OUT/leak_$m.json" > /dev/null
done
S=$OUT/split_video; T=$S/test.json
sobench export --split train=$S/train.json --split val=$S/val.json --images "$IMG" --out "$OUT/yolo_full"
sobench export --split train=$S/train.json --split val=$S/val.json --images "$IMG" --out "$OUT/yolo_tiles" --tile 320
# 320 px input on 1280x720 frames shrinks objects 4x, roughly what 640 px does to a 4K drone frame.
[ -f "$OUT/runs/full/weights/best.pt" ] || yolo detect train model=yolo11n.pt data=$OUT/yolo_full/data.yaml imgsz=320 epochs=60 batch=16 device=cpu workers=2 project=$OUT/runs name=full exist_ok=True plots=False
[ -f "$OUT/runs/tiles/weights/best.pt" ] || yolo detect train model=yolo11n.pt data=$OUT/yolo_tiles/data.yaml imgsz=320 epochs=8 batch=16 device=cpu workers=2 project=$OUT/runs name=tiles exist_ok=True plots=False
run() { local n=$1; shift; sobench predict --gt $T --images "$IMG" --out "$OUT/preds/$n.json" --device cpu "$@"; sobench report --gt $T --preds "$OUT/preds/$n.json" --images "$IMG" --out "$OUT/reports/$n" --name "$n" > /dev/null; }
run full --weights $OUT/runs/full/weights/best.pt --imgsz 320 --classes $OUT/yolo_full/classes.json
run full_sliced --weights $OUT/runs/full/weights/best.pt --imgsz 320 --mode slice+full --tile 320 --classes $OUT/yolo_full/classes.json
run tiles_sliced --weights $OUT/runs/tiles/weights/best.pt --imgsz 320 --mode slice+full --tile 320 --classes $OUT/yolo_tiles/classes.json
sobench compare $OUT/reports/full $OUT/reports/full_sliced $OUT/reports/tiles_sliced --labels "full frame" "full + slicing" "tiles + slicing" --out $OUT/comparison
