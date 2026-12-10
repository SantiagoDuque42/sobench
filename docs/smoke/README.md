# Smoke test on synthetic data (not a benchmark)

Produced by `scripts/smoke_test.sh` on a 4-core CPU: YOLO11n, 320 px input, 1280x720 toy frames
(16 "videos", 240 frames; video split, 45 test frames). It shows the pipeline works end to end
and that the effects go the expected way. The numbers say nothing about real imagery.

| method | AP50 all | AP50:95 all | recall <8px | recall 8-16px | recall 16-32px | recall 32-64px | ms/img (CPU) |
|---|---|---|---|---|---|---|---|
| full frame | 47.3 | 27.9 | 0.0 | 27.8 | 98.3 | 100.0 | 18 |
| full-frame model + slicing | 42.1 | 33.0 | 86.7 | 74.4 | 100.0 | 100.0 | 382 |
| tile-trained model + slicing | 99.6 | 76.3 | 83.3 | 100.0 | 100.0 | 100.0 | 312 |

Leak check: random-frame split put 100% of test frames next to a near-duplicate in train; the video split 0%.

Worth noticing: slicing a model trained on downscaled full frames recovers small objects but
precision on <8 px drops to 3.6% (it has never seen objects at that scale). Training on tiles
is what makes slicing pay off.

![comparison](comparison.png)
![misses of the full-frame model](full_frame_misses.jpg)
