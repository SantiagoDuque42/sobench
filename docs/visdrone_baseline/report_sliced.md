# e0_coco_sliced

Images: 1319  ·  operating point: score ≥ 0.3

Inference: 782.2 ms/image on CPU (x86_64) (slice+full)

## By object size (all classes, macro over classes)

| size | #GT | AP50 | AP50:95 | recall@op | precision@op | alert recall (centre hit, any class) |
|---|---|---|---|---|---|---|
| all | 68430 | 17.8 | 10.7 | 29.2 | 66.1 | 37.7 |
| <8px | 3472 | 1.5 | 0.4 | 0.2 | 46.2 | 0.9 |
| 8-16px | 14573 | 5.9 | 2.2 | 6.7 | 66.6 | 9.6 |
| 16-32px | 25815 | 13.8 | 6.6 | 22.7 | 65.8 | 30.1 |
| 32-64px | 16905 | 23.1 | 13.6 | 47.4 | 67.0 | 60.9 |
| >=64px | 7665 | 33.7 | 23.4 | 66.7 | 65.0 | 82.4 |

## By class (AP50 per size bucket)

| class | all | <8px | 8-16px | 16-32px | 32-64px | >=64px |
|---|---|---|---|---|---|---|
| pedestrian | 36.7 (n=14263) | 0.9 (n=909) | 15.6 (n=4540) | 42.9 (n=6037) | 63.6 (n=2320) | 77.5 (n=457) |
| people | 0.0 (n=6938) | 0.0 (n=888) | 0.0 (n=2583) | 0.0 (n=2784) | 0.0 (n=618) | 0.0 (n=65) |
| bicycle | 12.4 (n=2140) | 0.0 (n=179) | 0.7 (n=505) | 10.0 (n=880) | 28.0 (n=514) | 47.5 (n=62) |
| car | 55.7 (n=29015) | 7.0 (n=730) | 30.0 (n=4192) | 46.2 (n=10483) | 69.4 (n=8851) | 80.4 (n=4759) |
| van | 0.0 (n=3910) | 0.0 (n=75) | 0.0 (n=456) | 0.0 (n=1329) | 0.0 (n=1302) | 0.0 (n=748) |
| truck | 25.8 (n=2596) | 6.9 (n=19) | 2.8 (n=133) | 8.3 (n=521) | 20.7 (n=922) | 40.8 (n=1001) |
| tricycle | 0.0 (n=1395) | 0.0 (n=48) | 0.0 (n=241) | 0.0 (n=424) | 0.0 (n=529) | 0.0 (n=153) |
| awning-tricycle | 0.0 (n=714) | 0.0 (n=21) | 0.0 (n=85) | 0.0 (n=213) | 0.0 (n=286) | 0.0 (n=109) |
| bus | 30.0 (n=722) | 0.0 (n=4) | 0.4 (n=54) | 8.5 (n=155) | 23.3 (n=259) | 56.2 (n=250) |
| motor | 17.2 (n=6737) | 0.0 (n=599) | 9.0 (n=1784) | 22.1 (n=2989) | 26.3 (n=1304) | 34.8 (n=61) |

AP numbers are percentages. 'recall@op' / 'precision@op' use IoU ≥ 0.5 at the score threshold above.
'Alert recall' counts an object as found when any detection's centre lands on it, whatever the class,
which is what matters when the output is an alert rather than a box.

## Galleries



