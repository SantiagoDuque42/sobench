import math
import random

import numpy as np
import pytest

from sobench import coco, metrics, split
from sobench.export import tile_windows


def _gt(boxes, cats=((1, "swimmer"), (2, "boat"), (0, "ignored")), n_img=1):
    images = [{"id": i + 1, "file_name": f"v{i // 5}/f{i:04d}.jpg", "width": 1000, "height": 1000} for i in range(n_img)]
    anns = [{"id": k + 1, "image_id": img, "category_id": c, "bbox": b} for k, (img, c, b) in enumerate(boxes)]
    return {"images": images, "annotations": anns, "categories": [{"id": i, "name": n} for i, n in cats]}


def test_perfect_predictions_give_full_scores():
    gt = _gt([(1, 1, [10, 10, 5, 5]), (1, 1, [100, 100, 20, 20]), (1, 2, [300, 300, 80, 40])])
    preds = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9} for a in gt["annotations"]]
    r = metrics.evaluate(gt, preds, iou_thrs=(0.5, 0.75))
    for cname, rows in r["per_class"].items():
        assert rows["all"]["recall"] == 1.0
        assert rows["all"]["AP@0.5"] == pytest.approx(1.0)
    assert r["per_class"]["swimmer"]["<8px"]["n_gt"] == 1
    assert r["per_class"]["swimmer"]["16-32px"]["n_gt"] == 1


def test_small_offset_fails_iou_but_passes_centre():
    gt = _gt([(1, 1, [10, 10, 6, 6])])
    preds = [{"image_id": 1, "category_id": 1, "bbox": [13, 13, 6, 6], "score": 0.9}]  # IoU = 9/63 ~ 0.14
    r_iou = metrics.evaluate(gt, preds)
    r_ctr = metrics.evaluate(gt, preds, match="centre")
    assert r_iou["per_class"]["swimmer"]["all"]["recall"] == 0
    assert r_ctr["per_class"]["swimmer"]["all"]["recall"] == 1


def test_ignore_regions_drop_false_positives():
    gt = _gt([(1, 1, [10, 10, 10, 10]), (1, 0, [500, 500, 100, 100])])
    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [540, 540, 10, 10], "score": 0.95},  # inside ignore region
    ]
    r = metrics.evaluate(gt, preds)
    assert r["per_class"]["swimmer"]["all"]["precision"] == 1.0
    assert r["per_class"]["swimmer"]["all"]["AP@0.5"] == pytest.approx(1.0)
    assert "ignored" not in r["per_class"]


def test_bucket_ap_ignores_other_sizes():
    # big object missed, small one found: small-bucket AP must be perfect.
    gt = _gt([(1, 1, [10, 10, 5, 5]), (1, 1, [200, 200, 100, 100])])
    preds = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 5, 5], "score": 0.9}]
    r = metrics.evaluate(gt, preds)["per_class"]["swimmer"]
    assert r["<8px"]["AP@0.5"] == pytest.approx(1.0)
    assert r[">=64px"]["AP@0.5"] == 0.0
    assert r["all"]["recall"] == 0.5


def test_ap_matches_pycocotools_on_random_case():
    pc = pytest.importorskip("pycocotools.cocoeval")
    from pycocotools.coco import COCO

    rng = random.Random(1)
    boxes, preds = [], []
    n_img = 30
    for i in range(1, n_img + 1):
        for _ in range(rng.randint(0, 6)):
            x, y, w, h = rng.uniform(0, 900), rng.uniform(0, 900), rng.uniform(4, 90), rng.uniform(4, 90)
            c = rng.choice([1, 2])
            boxes.append((i, c, [x, y, w, h]))
            if rng.random() < 0.8:
                j = [v + rng.uniform(-0.15, 0.15) * max(w, h) for v in (x, y)] + [w * rng.uniform(0.8, 1.2), h * rng.uniform(0.8, 1.2)]
                preds.append({"image_id": i, "category_id": c, "bbox": j, "score": rng.random()})
        for _ in range(rng.randint(0, 3)):
            preds.append({"image_id": i, "category_id": rng.choice([1, 2]), "bbox": [rng.uniform(0, 900), rng.uniform(0, 900), 20, 20], "score": rng.random() * 0.7})
    gt = _gt(boxes, cats=((1, "swimmer"), (2, "boat")), n_img=n_img)
    for a in gt["annotations"]:
        a["area"] = a["bbox"][2] * a["bbox"][3]
        a["iscrowd"] = 0
    ours = metrics.evaluate(gt, preds, iou_thrs=(0.5,))["macro"]["all"]["AP@0.5"]

    c = COCO()
    c.dataset = gt
    c.createIndex()
    dt = c.loadRes(preds)
    e = pc.COCOeval(c, dt, "bbox")
    e.params.iouThrs = np.array([0.5])
    e.params.maxDets = [1000, 1000, 1000]
    e.evaluate()
    e.accumulate()
    p = e.eval["precision"][0, :, :, 0, -1]
    theirs = float(np.mean([p[:, k][p[:, k] > -1].mean() for k in range(p.shape[1])]))
    assert ours == pytest.approx(theirs, abs=0.01)


def test_video_split_has_no_shared_videos_and_random_does():
    images = [{"id": i, "file_name": f"vid{i // 10}/frame_{i % 10:05d}.jpg", "width": 100, "height": 100} for i in range(200)]
    anns = [{"id": i, "image_id": i, "category_id": 1, "bbox": [1, 1, 5, 5]} for i in range(200)]
    d = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "swimmer"}]}
    out, info = split.split(d, by="video", seed=0)
    vids = {k: {coco.filename_group(im["file_name"]) for im in v["images"]} for k, v in out.items()}
    assert not (vids["train"] & vids["test"]) and not (vids["train"] & vids["val"])
    assert sum(len(v["images"]) for v in out.values()) == 200
    out_r, _ = split.split(d, by="random", seed=0)
    vr = {k: {coco.filename_group(im["file_name"]) for im in v["images"]} for k, v in out_r.items()}
    assert vr["train"] & vr["test"]


def test_group_key_detection():
    ims = [{"id": 1, "file_name": "a.jpg", "source": {"folder_name": "DJI_1"}}, {"id": 2, "file_name": "b.jpg", "source": {"folder_name": "DJI_2"}}]
    assert coco.detect_group_key(ims) == "source.folder_name"
    assert coco.filename_group("DJI_0057_000123.jpg") == "DJI_0057"
    assert coco.filename_group("seq3/0042.jpg") == "seq3"


def test_tiles_cover_image():
    wins = tile_windows(1920, 1080, 640, 0.2)
    cov = np.zeros((1080, 1920), bool)
    for x0, y0, x1, y1 in wins:
        assert x1 - x0 <= 640 and y1 - y0 <= 640
        cov[y0:y1, x0:x1] = True
    assert cov.all()
