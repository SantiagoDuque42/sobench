#!/usr/bin/env bash
# Full SeaDronesSee (Object Detection v2) benchmark. Needs a CUDA GPU for the
# training steps; everything else runs on CPU. Each step is skipped when its
# output already exists, so the script can be re-run after an interruption.
#
#   DATA=/data/seadronessee GPU=0 bash scripts/run_benchmark.sh
#
# Expected layout after unzipping the official download (adjust the four
# variables below if yours differs; `sobench inspect` tells you if it worked):
#   $DATA/images/train/*.jpg  $DATA/images/val/*.jpg
#   $DATA/annotations/instances_train.json  instances_val.json
# The official test labels are not public, so the benchmark re-splits the
# labelled train+val pool by video into its own train/val/test.
set -euo pipefail

DATA=${DATA:?set DATA to the dataset root}
IMG_ROOT=${IMG_ROOT:-$DATA/images}
ANN_TRAIN=${ANN_TRAIN:-$DATA/annotations/instances_train.json:train/}
ANN_VAL=${ANN_VAL:-$DATA/annotations/instances_val.json:val/}
ANNS=${ANNS:-"$ANN_TRAIN $ANN_VAL"}   # all labelled COCO files, merged then re-split by video
E0_MAP=${E0_MAP:-'{"person":"swimmer","boat":"boat"}'}  # COCO class -> dataset class for the no-training baseline
OUT=${OUT:-results}
GPU=${GPU:-0}
TILE=${TILE:-640}
YOLO=${YOLO:-yolo11s.pt}          # COCO-pretrained start point (public Ultralytics weights)
YOLO_EPOCHS=${YOLO_EPOCHS:-40}
RFDETR_VARIANT=${RFDETR_VARIANT:-medium}
RFDETR_EPOCHS=${RFDETR_EPOCHS:-30}
SCORE=${SCORE:-0.3}              # operating point used in the reports
SKIP_RFDETR=${SKIP_RFDETR:-0}

mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
step() { echo; echo "=== $*"; }

step "0. dataset stats"
[ -f "$OUT/inspect.txt" ] || sobench inspect $ANNS | tee "$OUT/inspect.txt"

step "1. splits: by video (leak-free) and random frames (the common mistake)"
KEY=${KEY:-auto}   # set KEY=hash if inspect reports no video key
for mode in video random; do
  [ -f "$OUT/split_$mode/test.json" ] || sobench split $ANNS --by $mode --key $KEY --images "$IMG_ROOT" --seed 0 --out "$OUT/split_$mode"
done

step "2. leak check"
for mode in video random; do
  [ -f "$OUT/leak_$mode.json" ] || sobench leak --train "$OUT/split_$mode/train.json" --test "$OUT/split_$mode/test.json" --images "$IMG_ROOT" --out "$OUT/leak_$mode.json"
done

TEST="$OUT/split_video/test.json"
pred_and_report() {  # name, then sobench predict args
  local name=$1; shift
  [ -f "$OUT/preds/$name.json" ] || sobench predict --gt "$TEST" --images "$IMG_ROOT" --out "$OUT/preds/$name.json" --device "$GPU" "$@"
  [ -f "$OUT/reports/$name/metrics.json" ] || sobench report --gt "$TEST" --preds "$OUT/preds/$name.json" --images "$IMG_ROOT" --out "$OUT/reports/$name" --score-thr "$SCORE" --name "$name" > /dev/null
}

step "3. off-the-shelf COCO detector, no training ($E0_MAP)"
pred_and_report e0_coco_full --weights "$YOLO" --imgsz 640 --name-map "$E0_MAP"
pred_and_report e0_coco_sliced --weights "$YOLO" --imgsz 640 --mode slice+full --tile $TILE --name-map "$E0_MAP"

step "4. exports"
S=$OUT/split_video
[ -f "$OUT/yolo_full/data.yaml" ]  || sobench export --split train=$S/train.json --split val=$S/val.json --images "$IMG_ROOT" --out "$OUT/yolo_full"
[ -f "$OUT/yolo_tiles/data.yaml" ] || sobench export --split train=$S/train.json --split val=$S/val.json --images "$IMG_ROOT" --out "$OUT/yolo_tiles" --tile $TILE
R=$OUT/split_random
[ -f "$OUT/yolo_full_random/data.yaml" ] || sobench export --split train=$R/train.json --split val=$R/val.json --images "$IMG_ROOT" --out "$OUT/yolo_full_random"

step "5. YOLO fine-tuned on full frames @640 (the usual baseline)"
[ -f "$OUT/runs/full/weights/best.pt" ] || yolo detect train model=$YOLO data=$OUT/yolo_full/data.yaml imgsz=640 epochs=$YOLO_EPOCHS batch=16 device=$GPU project=$OUT/runs name=full exist_ok=True
pred_and_report e1_yolo_full --weights "$OUT/runs/full/weights/best.pt" --imgsz 640 --classes "$OUT/yolo_full/classes.json"
pred_and_report e2_yolo_full_sliced --weights "$OUT/runs/full/weights/best.pt" --imgsz 640 --mode slice+full --tile $TILE --classes "$OUT/yolo_full/classes.json"

step "6. YOLO fine-tuned on ${TILE}px tiles + sliced inference"
[ -f "$OUT/runs/tiles/weights/best.pt" ] || yolo detect train model=$YOLO data=$OUT/yolo_tiles/data.yaml imgsz=$TILE epochs=$YOLO_EPOCHS batch=16 device=$GPU project=$OUT/runs name=tiles exist_ok=True
pred_and_report e3_yolo_tiles_sliced --weights "$OUT/runs/tiles/weights/best.pt" --imgsz $TILE --mode slice+full --tile $TILE --classes "$OUT/yolo_tiles/classes.json"

if [ "$SKIP_RFDETR" != 1 ]; then
  step "7. RF-DETR ($RFDETR_VARIANT) fine-tuned on tiles + sliced inference"
  [ -f "$OUT/coco_tiles/train/_annotations.coco.json" ] || sobench export --format coco --split train=$S/train.json --split val=$S/val.json --images "$IMG_ROOT" --out "$OUT/coco_tiles" --tile $TILE
  [ -f "$OUT/runs/rfdetr/checkpoint_best_total.pth" ] || CUDA_VISIBLE_DEVICES=$GPU python scripts/train_rfdetr.py "$OUT/coco_tiles" "$OUT/runs/rfdetr" --variant $RFDETR_VARIANT --epochs $RFDETR_EPOCHS
  pred_and_report e4_rfdetr_tiles_sliced --backend rfdetr --rfdetr-variant $RFDETR_VARIANT --weights "$OUT/runs/rfdetr/checkpoint_best_total.pth" --mode slice+full --tile $TILE --classes "$OUT/coco_tiles/classes.json"
fi

step "8. leak demo: same recipe as step 5, trained and tested on a random-frame split"
[ -f "$OUT/runs/full_random/weights/best.pt" ] || yolo detect train model=$YOLO data=$OUT/yolo_full_random/data.yaml imgsz=640 epochs=$YOLO_EPOCHS batch=16 device=$GPU project=$OUT/runs name=full_random exist_ok=True
RT=$OUT/split_random/test.json
[ -f "$OUT/preds/leak_random.json" ] || sobench predict --gt "$RT" --images "$IMG_ROOT" --out "$OUT/preds/leak_random.json" --weights "$OUT/runs/full_random/weights/best.pt" --classes "$OUT/yolo_full_random/classes.json" --device "$GPU"
[ -f "$OUT/reports/leak_random/metrics.json" ] || sobench report --gt "$RT" --preds "$OUT/preds/leak_random.json" --out "$OUT/reports/leak_random" --score-thr "$SCORE" --name "random split (leaky)" > /dev/null

step "9. comparison"
R=$OUT/reports
reps=($R/e0_coco_full $R/e1_yolo_full $R/e2_yolo_full_sliced $R/e3_yolo_tiles_sliced)
labs=("COCO off-the-shelf" "YOLO full frame" "YOLO full + slicing" "YOLO tiles + slicing")
if [ -f "$R/e4_rfdetr_tiles_sliced/metrics.json" ]; then reps+=($R/e4_rfdetr_tiles_sliced); labs+=("RF-DETR tiles + slicing"); fi
sobench compare "${reps[@]}" --labels "${labs[@]}" --out "$OUT/comparison"
sobench compare $R/leak_random $R/e1_yolo_full --labels "random-frame split (leaky)" "video split (honest)" --out "$OUT/leak_comparison"
echo; echo "Done. See $OUT/comparison.md, $OUT/comparison.png, $OUT/leak_*.json, $OUT/reports/*/report.md"
