# VisDrone: CPU-only results (no training)

Produced with `scripts/run_visdrone.sh`, steps 0–3, on a 4-core CPU, 10 Dec 2026.
Pool: VisDrone2019-DET train + val + test-dev (8,629 images, 321 clips), re-split by clip
(seed 0): train 6,085 images / 123 clips, val 1,225 / 99, test 1,319 / 99.

| method | AP50 all* | recall <8px | 8-16px | 16-32px | 32-64px | >=64px | ms/img (CPU) |
|---|---|---|---|---|---|---|---|
| COCO YOLO11s, full frame @640 | 10.0 | 0.0 | 0.8 | 8.0 | 28.0 | 54.1 | 83 |
| COCO YOLO11s + 640 px slicing | 17.8 | 0.2 | 6.7 | 22.7 | 47.4 | 66.7 | 782 |

\*Macro over 10 classes; people, van, tricycle and awning-tricycle have no COCO class and score 0.

Leak check (`leak_random.json`, `leak_video.json`): on a random split, 99.4% of test images come
from clips that are also in train; on the clip split, 0%. Perceptual-hash near-duplicates: under 1% either way
(frames are sampled far apart and the drone moves, so the leak is "same scene, shifted view").

Full per-class tables: `report_full.md`, `report_sliced.md`. The fine-tuned runs need a GPU.

![comparison](comparison_e0.png)
![smallest misses, full frame](full_frame_misses.jpg)
