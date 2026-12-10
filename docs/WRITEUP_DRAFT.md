# Your drone detector is probably blind below 16 pixels. Here's how to measure it.

_Draft. The numbers without brackets are measured (VisDrone, December 2026, see `docs/visdrone_baseline/`). Numbers in [brackets] come from `results_visdrone/` after the GPU run of `scripts/run_visdrone.sh`. Don't publish until they're filled in. A maritime chapter on SeaDronesSee follows once its site is back online._

## The short version

I benchmarked the usual ways to detect tiny objects on VisDrone2019-DET: 8,629 public drone images of streets and squares, with 471,000 labelled cars, pedestrians, bikes and buses. 28% of the objects are smaller than 16 px.

1. **mAP hides the problem.** An off-the-shelf COCO YOLO11s finds 54% of objects larger than 64 px, 8% of those between 16 and 32 px, and 0.8% of those between 8 and 16 px. Its car AP50 is 73.5 above 64 px and 1.0 below 8 px.
2. **Slicing alone isn't enough.** SAHI-style sliced inference with the same model raises recall at 8–16 px from 0.8% to 6.7%, at 9× the inference cost. Training on tiles takes it to [D]%.
3. **A random split flatters you.** In a random frame split, 99% of test images come from video clips that also appear in training. The same training recipe scores [X] AP50 on a random split and [Z] on a split by clip.

Code, splits and every number are public: [repo link].

## Why tiny objects get lost

Most detectors take 640 px input. A 1920 px drone frame is shrunk 3×, so a 9 px pedestrian becomes 3 px, and no architecture recovers what the resize threw away.

The well-known fixes:

- **Sliced inference** (popularised by SAHI): cut the frame into overlapping 640 px tiles, detect on each, merge.
- **Train on tiles**, so the model learns objects at the scale it will see them.

Bolting them on is easy. Knowing whether they helped is the hard part, and that takes an honest test set and metrics that look at small objects on their own.

## Step 1: an evaluation you can trust

Drone datasets are frames from videos. Shuffle frames randomly into train and test, and the model is graded on places, vehicles and lighting it has already seen.

VisDrone images come from 321 clips. `sobench split --by video` keeps each clip on one side (here 123 clips for train, 99 for val, 99 for test). `sobench leak` checks two things: clips shared between splits (99.4% of test images on a random split, 0% on the clip split) and near-identical frames by perceptual hash.

One honest caveat: on VisDrone, the hash check finds few exact near-duplicates (under 1%), because frames are sampled far apart while the drone moves. The leak there is "same street, shifted view". The training gap measures it best:

| split | test images from clips seen in training | AP50 of the same recipe |
|---|---|---|
| random frames | 99.4% | [inflated] |
| by clip | 0% | [honest] |

## Step 2: break the score down by object size

Buckets by the square root of box area: <8, 8–16, 16–32, 32–64, ≥64 px.

Off-the-shelf COCO YOLO11s, no training, 1,319 test images:

| object size | share of objects | recall, full frame | recall, sliced | car AP50, full → sliced |
|---|---|---|---|---|
| <8 px | 5% | 0.0% | 0.2% | 1.0 → 7.0 |
| 8–16 px | 21% | 0.8% | 6.7% | 8.8 → 30.0 |
| 16–32 px | 38% | 8.0% | 22.7% | 26.3 → 46.2 |
| 32–64 px | 25% | 28.0% | 47.4% | 53.7 → 69.4 |
| ≥64 px | 11% | 54.1% | 66.7% | 73.5 → 80.4 |

(Recall is at score ≥ 0.3 and IoU ≥ 0.5, over the six classes COCO also has. Slicing: 640 px tiles with 20% overlap, plus the full frame.)

[chart: docs/visdrone_baseline/comparison_e0.png, later results_visdrone/comparison.png]

The report also includes **alert recall**: an object counts as found if any detection is centred on it, whatever the class. At 6 px, a one-pixel offset can drop IoU below 0.5 even when the detector clearly found the object. If your product raises an alert rather than drawing boxes, that's the number your operator cares about.

## Step 3: what moved the numbers

| method | AP50 | recall <8 px | recall 8–16 px | ms/frame ([GPU]) |
|---|---|---|---|---|
| COCO detector, full frame | 10.0* | 0.0 | 0.8 | |
| COCO detector + slicing | 17.8* | 0.2 | 6.7 | |
| YOLO11s fine-tuned, full frame | [ ] | [ ] | [ ] | |
| + slicing | [ ] | [ ] | [ ] | |
| YOLO11s trained on tiles + slicing | [ ] | [ ] | [ ] | |
| RF-DETR-M trained on tiles + slicing | [ ] | [ ] | [ ] | |

\*Macro over all ten classes. Four classes have no COCO equivalent and score zero, so compare these rows by recall.

What I'd tell a team in this position: [2–3 sentences once the GPU results are in. On synthetic data, slicing a model trained on full frames raised small-object recall but collapsed precision. Training on tiles is what made slicing pay off. Check that this holds on VisDrone before claiming it.]

## The trade-off nobody shows you

Slicing a 1920×1080 frame into 640 px tiles means 9 forward passes instead of one: 83 → 782 ms per frame on a laptop-class CPU. On a server GPU that's fine. On a Jetson it can be the difference between real time and not. The right tile size and overlap depend on the smallest object you must catch and the frame rate you need. It's a decision, not a default.

## Try it on your own data

`sobench` works on any COCO-format dataset:

```bash
sobench split your.json --by video --out splits/
sobench leak --train splits/train.json --test splits/test.json --images imgs/
sobench report --gt splits/test.json --preds your_preds.json --images imgs/ --out report/
```

If your model looks good in validation and disappoints in the field, I offer a fixed-price small-object diagnostic: an honest evaluation set, error analysis by object size, a quick tiling test, and a written plan. [contact]

_Data: VisDrone2019-DET (Zhu et al., AISKYEYE, Tianjin University). Images aren't redistributed here. Weights: public COCO-pretrained Ultralytics YOLO11 and RF-DETR._
