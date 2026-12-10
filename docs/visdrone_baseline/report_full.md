# e0_coco_full

Images: 1319  ·  operating point: score ≥ 0.3

Inference: 83.2 ms/image on CPU (x86_64) (full)

## By object size (all classes, macro over classes)

| size | #GT | AP50 | AP50:95 | recall@op | precision@op | alert recall (centre hit, any class) |
|---|---|---|---|---|---|---|
| all | 68430 | 10.0 | 6.0 | 16.2 | 70.9 | 20.7 |
| <8px | 3472 | 0.1 | 0.0 | 0.0 | – | 0.0 |
| 8-16px | 14573 | 1.4 | 0.5 | 0.8 | 85.7 | 1.4 |
| 16-32px | 25815 | 6.0 | 2.5 | 8.0 | 70.3 | 10.8 |
| 32-64px | 16905 | 13.7 | 7.3 | 28.0 | 71.6 | 35.4 |
| >=64px | 7665 | 27.2 | 17.4 | 54.1 | 70.0 | 67.4 |

## By class (AP50 per size bucket)

| class | all | <8px | 8-16px | 16-32px | 32-64px | >=64px |
|---|---|---|---|---|---|---|
| pedestrian | 19.6 (n=14263) | 0.5 (n=909) | 3.5 (n=4540) | 19.7 (n=6037) | 46.1 (n=2320) | 72.1 (n=457) |
| people | 0.0 (n=6938) | 0.0 (n=888) | 0.0 (n=2583) | 0.0 (n=2784) | 0.0 (n=618) | 0.0 (n=65) |
| bicycle | 2.8 (n=2140) | 0.0 (n=179) | 0.2 (n=505) | 1.2 (n=880) | 5.9 (n=514) | 35.4 (n=62) |
| car | 39.4 (n=29015) | 1.0 (n=730) | 8.8 (n=4192) | 26.3 (n=10483) | 53.7 (n=8851) | 73.5 (n=4759) |
| van | 0.0 (n=3910) | 0.0 (n=75) | 0.0 (n=456) | 0.0 (n=1329) | 0.0 (n=1302) | 0.0 (n=748) |
| truck | 15.3 (n=2596) | 0.0 (n=19) | 0.5 (n=133) | 4.3 (n=521) | 9.5 (n=922) | 27.7 (n=1001) |
| tricycle | 0.0 (n=1395) | 0.0 (n=48) | 0.0 (n=241) | 0.0 (n=424) | 0.0 (n=529) | 0.0 (n=153) |
| awning-tricycle | 0.0 (n=714) | 0.0 (n=21) | 0.0 (n=85) | 0.0 (n=213) | 0.0 (n=286) | 0.0 (n=109) |
| bus | 16.3 (n=722) | 0.0 (n=4) | 0.0 (n=54) | 1.4 (n=155) | 7.3 (n=259) | 38.3 (n=250) |
| motor | 6.5 (n=6737) | 0.0 (n=599) | 1.0 (n=1784) | 7.4 (n=2989) | 14.0 (n=1304) | 25.2 (n=61) |

AP numbers are percentages. 'recall@op' / 'precision@op' use IoU ≥ 0.5 at the score threshold above.
'Alert recall' counts an object as found when any detection's centre lands on it, whatever the class,
which is what matters when the output is an alert rather than a box.

## Galleries

![misses](full_frame_misses.jpg)


