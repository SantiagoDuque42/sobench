"""Converters from other annotation formats to COCO (with a video id per image)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from . import coco

# VisDrone-DET: x,y,w,h,score,category,truncation,occlusion
# category 0 = ignored region, 11 = 'others' (also treated as ignore by the official toolkit).
VISDRONE_CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def visdrone(root: str | Path, prefix: str = "") -> dict:
    """root holds images/ and annotations/. File names look like
    0000001_02999_d_0000005.jpg: the first field is the source video clip."""
    root = Path(root)
    cats = [{"id": 0, "name": "ignored"}] + [{"id": i + 1, "name": n} for i, n in enumerate(VISDRONE_CLASSES)]
    images, anns = [], []
    for k, img_path in enumerate(sorted((root / "images").glob("*.jpg")), start=1):
        with Image.open(img_path) as im:
            w, h = im.size
        stem = img_path.stem
        images.append({"id": k, "file_name": prefix + img_path.name, "width": w, "height": h, "video_id": stem.split("_")[0], "frame_no": int(stem.split("_")[1])})
        txt = root / "annotations" / f"{stem}.txt"
        if not txt.exists():
            continue
        for line in txt.read_text().splitlines():
            f = [int(v) for v in line.strip().rstrip(",").split(",")[:8] if v != ""]
            if len(f) < 6:
                continue
            x, y, bw, bh, score, cat = f[:6]
            if bw <= 0 or bh <= 0:
                continue
            cid = 0 if (cat in (0, 11) or score == 0) else cat
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": cid, "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0})
    return {"images": images, "annotations": anns, "categories": cats}
