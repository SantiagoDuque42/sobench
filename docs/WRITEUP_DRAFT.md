# Your drone detector is probably blind below 12 pixels. Here's how to measure it.

_Draft. Every number in [brackets] comes from `results/` after `scripts/run_benchmark.sh` has run. Do not publish until they are filled in._

## The short version

I benchmarked the usual ways to detect tiny objects on SeaDronesSee, a public dataset of drone footage over open water: swimmers, boats, buoys and life-saving gear, many of them only a few pixels wide. Three findings:

1. **A random train/test split flatters the model by [X] AP50 points.** [Y]% of test frames had a near-identical frame in training. Split by video and the honest number is [Z].
2. **Overall mAP hides the problem.** The standard fine-tuned YOLO reaches [A] AP50 overall, but finds only [B]% of objects under 8 px and [C]% of those between 8 and 16 px.
3. **Tiles fix most of it, at a cost.** Training on 640 px tiles and slicing at inference lifts recall under 16 px from [C]% to [D]%. Inference becomes [E]× slower, which matters on a Jetson.

Code, splits and every number are public: [repo link].

## Why tiny objects get lost

A typical drone frame is about 4K wide. Most detectors take 640 px input, so a swimmer who is 8 px wide in the original becomes about 1 px. No architecture recovers information that the resize threw away.

Two fixes are well known:

- **Sliced inference** (popularised by SAHI): cut the frame into overlapping 640 px tiles, detect on each, and merge.
- **Train on tiles**, so the model learns objects at the scale it will see them.

They are easy to bolt on. The hard part is knowing whether they helped. That needs an honest test set and metrics that look at small objects specifically.

## Step 1: an evaluation you can trust

Drone datasets are frames from videos. Consecutive frames are almost the same image. Shuffle frames randomly into train and test, and the test set is full of near-copies of training images.

On SeaDronesSee:

| split | test frames with a near-duplicate in train | AP50 of the same recipe |
|---|---|---|
| random frames | [Y]% | [inflated] |
| by video | [~0]% | [honest] |

`sobench leak` finds this with two checks: videos shared between splits, and perceptual-hash near-duplicates. The second one works even when the dataset has no video ids.

## Step 2: break the score down by object size

Buckets by the square root of box area: <8, 8–16, 16–32, 32–64, ≥64 px.

[chart: results/comparison.png, recall by size bucket per method]

I also report **alert recall**: an object counts as found if any detection is centred on it, whatever the class. At 6 px, a one-pixel offset can drop IoU below 0.5 even when the detector clearly found the swimmer. If your product raises an alert rather than drawing boxes, alert recall is the number your operator cares about.

## Step 3: what moved the numbers

| method | AP50 | recall <8 px | recall 8–16 px | ms/frame ([GPU]) |
|---|---|---|---|---|
| COCO detector, no training | | | | |
| YOLO11s fine-tuned, full frame | | | | |
| + sliced inference | | | | |
| YOLO11s trained on tiles + slicing | | | | |
| RF-DETR-M trained on tiles + slicing | | | | |

What I'd tell a team in this position: [2–3 sentences once the results are in. For example: slicing a model trained on full frames buys recall but costs precision; training on tiles is what makes slicing pay off; the stronger detector matters less than the tiling decision].

## The trade-off nobody shows you

Slicing a 4K frame into 640 px tiles means [N] forward passes instead of one. On a server GPU that's fine. On an edge device it can be the difference between real time and not. The right setting depends on the smallest object you must catch and the frame rate you need, so it is a decision, not a default.

## Try it on your own data

`sobench` works on any COCO-format dataset:

```bash
pip install sobench   # or clone the repo
sobench split your.json --by video --out splits/
sobench leak --train splits/train.json --test splits/test.json --images imgs/
sobench report --gt splits/test.json --preds your_preds.json --images imgs/ --out report/
```

If your model looks good in validation and disappoints in the field, I offer a fixed-price small-object diagnostic: an honest evaluation set, error analysis by object size, a quick tiling test, and a written plan. [contact]

_Dataset: SeaDronesSee (Kiefer et al., WACV 2022), CC0. Weights: public COCO-pretrained Ultralytics YOLO11 and RF-DETR._
