# sobench: small-object detection, measured honestly

Most detection models look fine on a validation set and miss the objects that matter in the field: the 6-pixel swimmer, the buoy, the far-away boat. Usually two things are behind it.

1. **The validation number is inflated.** Frames from the same drone video end up in both train and test, so the model is graded on near-copies of what it trained on.
2. **mAP hides object size.** A model can be excellent above 32 px and nearly blind below 12 px, and the overall score barely shows it.

`sobench` is a small, dependency-light toolkit that makes both visible, plus a reproducible benchmark on the public [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) drone dataset, with the maritime [SeaDronesSee](https://seadronessee.cs.uni-tuebingen.de) dataset as a second target, that compares the usual fixes: slicing (SAHI-style) inference, training on tiles, and a stronger detector (RF-DETR).

## What it does

| command | what you get |
|---|---|
| `sobench inspect` | images, classes, videos found, object-size percentiles and share per size bucket |
| `sobench split --by video` | train/val/test with whole videos on one side, balanced by object count. `--by random` makes the leaky version for comparison. `--key hash` rebuilds sequences from near-duplicate frames when the dataset has no video id |
| `sobench leak` | shared videos between two splits, and % of test frames that have a near-duplicate (perceptual hash) in train |
| `sobench export` | YOLO or COCO-folder (RF-DETR) training sets, full-frame or cut into overlapping tiles; ignore regions are masked |
| `sobench predict` | detections for a split with YOLO/RT-DETR (Ultralytics) or RF-DETR, full frame, sliced, or both merged; logs ms/image |
| `sobench report` | AP50, AP50:95, recall and precision at your operating point **per size bucket and class**, "alert recall" (any detection centred on the object, any class), charts, and galleries of the smallest misses and most confident false alarms |
| `sobench compare` | one table and one recall-by-size chart across methods |

Size buckets are `<8, 8–16, 16–32, 32–64, ≥64 px` (square root of box area, original resolution). Per-bucket AP follows the COCO convention; the all-size AP50 is unit-tested against `pycocotools`.

What the leak check can and can't see: the shared-video count is exact when a video id exists. The perceptual-hash check catches near-identical frames, as from hovering drones or consecutive video frames, but it doesn't catch the same scene seen from a shifted viewpoint. On VisDrone, a random split put 99% of test images in clips that also appear in train, yet only 0.2–0.7% were hash near-duplicates, because frames are sampled far apart while the drone moves. The training gap between a random and a video split (step 8 of the benchmark) is the real measure of the leak.

Why "alert recall"? At 6 px, a one-pixel offset can push IoU below 0.5 even when the detector clearly found the object. When the product is an alert ("someone is in the water here"), a centre hit is the number the operator cares about. Both are reported, side by side.

## Install

```bash
pip install -e ".[yolo]"          # Ultralytics + PyTorch
pip install -e ".[rfdetr]"        # optional, for RF-DETR
pip install -e ".[dev]" && pytest # tests
```

## Run the VisDrone benchmark (available now)

```bash
DATA=/data/visdrone GPU=0 bash scripts/run_visdrone.sh
```

This downloads VisDrone2019-DET (about 2 GB, from the Ultralytics mirror of the official zips) and converts it to COCO. Each image keeps its video-clip id, which is the first field of the file name, e.g. `0000001_02999_d_0000005.jpg`. It then pools train, val and test-dev (8,629 images, 321 clips) and re-splits them by clip. The off-the-shelf baseline maps COCO classes to VisDrone ones (person→pedestrian, car, bus, truck, motorcycle→motor, bicycle). Classes without a COCO equivalent score zero for that run, so read its per-class table.

VisDrone has no stated licence. Publishing benchmark results and code is standard practice, but don't redistribute the images, and ask the VisDrone team before you use it commercially (e.g. to train a model for a client).

## Run the SeaDronesSee benchmark

1. Download **Object Detection v2** from the [SeaDronesSee dataset page](https://seadronessee.cs.uni-tuebingen.de/dataset) and unzip it.
2. Check the layout and whether a video id was found:
   ```bash
   sobench inspect /data/sds/annotations/instances_train.json:train/ /data/sds/annotations/instances_val.json:val/
   ```
   The `:train/` suffix prefixes file names so train and val images share one root (`/data/sds/images`). If `video key` says *file name*, re-run the benchmark with `KEY=hash`.
3. Run everything (skips steps that are already done):
   ```bash
   DATA=/data/sds GPU=0 bash scripts/run_benchmark.sh
   ```

The official test labels are not public, so the labelled train+val pool is re-split by video into the benchmark's own train/val/test (70/15/15, seed 0).

### Experiments

| id | detector | trained on | inference |
|---|---|---|---|
| e0 | YOLO11s, COCO weights, person→swimmer, boat→boat | nothing | full frame @640 |
| e1 | YOLO11s | full frames @640 | full frame @640 |
| e2 | same as e1 | full frames @640 | full frame + 640 px slices |
| e3 | YOLO11s | 640 px tiles | full frame + 640 px slices |
| e4 | RF-DETR (medium) | 640 px tiles | full frame + 640 px slices |
| leak | same recipe as e1 | random-frame split | evaluated on its own random test split |

e0 can only predict swimmer and boat, so read its per-class table; its macro AP counts the other classes as zero.

All runs evaluate on the same video-split test set, except *leak*, whose point is to show how much a random split flatters the same recipe.

### Compute

CPU is enough for splitting, leak checks, export and reports. Training needs a CUDA GPU. Rough plan for one 24 GB GPU (A10G / RTX 4090 class): about 2 h per YOLO run, 4–6 h for RF-DETR-M on tiles, about 30 min of sliced inference per method. On AWS, a `g5.xlarge` (1× A10G) was listed at about $1.12/h on demand and $0.73/h spot in eu-west-1 in December 2026 ([source](https://www.doit.com/compute/spot/eu-west-1/g5.xlarge)); check current prices before you start.

## Smoke test without the dataset

`scripts/make_synthetic.py` draws a toy "drone over sea" dataset (tiny swimmers, buoys, boats, sun glints, drifting across frames of 16 short "videos"). It exists to check the pipeline end to end on a laptop CPU. Its numbers mean nothing about real data.

```bash
python scripts/make_synthetic.py /tmp/synth
bash scripts/smoke_test.sh /tmp/synth /tmp/smoke
```

## Licence

Code: MIT. SeaDronesSee data: CC0 1.0, by Kiefer et al., University of Tübingen. Cite their paper if you use the benchmark: *SeaDronesSee: A Maritime Benchmark for Detecting Humans in Open Water*, WACV 2022.
