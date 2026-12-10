"""Export a COCO split to training formats, optionally cut into overlapping tiles.

* YOLO / Ultralytics: images/ + labels/ + data.yaml
* RF-DETR / D-FINE (COCO): <split>/_annotations.coco.json + images (Roboflow layout)

Tiling is how small objects become learnable: a 6 px swimmer in a 3840 px frame
shrinks to 1 px when the whole frame is resized to 640. Train on tiles,
infer on tiles (sobench.predict --slice) and the object keeps its pixels.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw

from . import coco


def class_map(d: dict) -> list[dict]:
    ign = coco.ignore_category_ids(d)
    return [c for c in sorted(d["categories"], key=lambda c: c["id"]) if c["id"] not in ign]


def tile_windows(w: int, h: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if w <= tile and h <= tile:
        return [(0, 0, w, h)]
    step = max(1, int(tile * (1 - overlap)))

    def starts(n):
        if n <= tile:
            return [0]
        s = list(range(0, n - tile, step))
        s.append(n - tile)
        return sorted(set(s))

    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in starts(h) for x in starts(w)]


def _clip(b, win, min_vis=0.5):
    x, y, w, h = b
    x0, y0, x1, y1 = win
    cx0, cy0 = max(x, x0), max(y, y0)
    cx1, cy1 = min(x + w, x1), min(y + h, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    if (cx1 - cx0) * (cy1 - cy0) < min_vis * w * h:
        return None
    return [cx0 - x0, cy0 - y0, cx1 - cx0, cy1 - cy0]


def _iter_samples(d, images_dir, tile, overlap, neg_keep, seed, mask_ignore=True):
    """Yield (out_name, PIL image or src path, width, height, [(cat_id, bbox), ...])."""
    rng = random.Random(seed)
    ign = coco.ignore_category_ids(d)
    by_img = coco.anns_by_image(d)
    for im in d["images"]:
        anns = by_img.get(im["id"], [])
        objs = [(a["category_id"], a["bbox"]) for a in anns if a["category_id"] not in ign and not a.get("iscrowd", 0)]
        regs = [a["bbox"] for a in anns if a["category_id"] in ign or a.get("iscrowd", 0)]
        src = Path(images_dir) / im["file_name"]
        stem = Path(im["file_name"]).with_suffix("").as_posix().replace("/", "__")
        if not tile:
            if regs and mask_ignore:
                img = Image.open(src).convert("RGB")
                _mask(img, regs)
                yield f"{stem}.jpg", img, im["width"], im["height"], objs
            else:
                yield f"{stem}{src.suffix}", src, im["width"], im["height"], objs
            continue
        img = None
        for win in tile_windows(im["width"], im["height"], tile, overlap):
            t_objs = [(c, cb) for c, b in objs if (cb := _clip(b, win)) is not None]
            if not t_objs and rng.random() > neg_keep:
                continue
            if img is None:
                img = Image.open(src).convert("RGB")
                if regs and mask_ignore:
                    _mask(img, regs)
            crop = img.crop(win)
            yield f"{stem}__{win[0]}_{win[1]}.jpg", crop, win[2] - win[0], win[3] - win[1], t_objs


def _mask(img, regs):
    """Paint ignore regions grey so the model is neither rewarded nor punished there."""
    d = ImageDraw.Draw(img)
    for x, y, w, h in regs:
        d.rectangle([x, y, x + w, y + h], fill=(114, 114, 114))


def _put(obj, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, Path):
        if not dst.exists():
            try:
                os.symlink(obj.resolve(), dst)
            except OSError:
                import shutil

                shutil.copy(obj, dst)
    else:
        obj.save(dst, quality=95)


def to_yolo(splits: dict[str, str], images_dir, out_dir, tile=0, overlap=0.2, neg_keep=0.1, tile_splits=("train", "val"), seed=0):
    """splits: {'train': path.json, 'val': path.json, ...}. Only `tile_splits` get tiled:
    validation during training on tiles is fine, final evaluation always runs on full frames."""
    out_dir = Path(out_dir)
    first = coco.load(next(iter(splits.values())))
    cmap = class_map(first)
    idx = {c["id"]: i for i, c in enumerate(cmap)}
    for split, path in splits.items():
        d = coco.load(path)
        t = tile if split in tile_splits else 0
        n = 0
        for name, obj, w, h, objs in _iter_samples(d, images_dir, t, overlap, neg_keep, seed):
            _put(obj, out_dir / "images" / split / name)
            lines = [
                f"{idx[c]} {(b[0] + b[2] / 2) / w:.6f} {(b[1] + b[3] / 2) / h:.6f} {b[2] / w:.6f} {b[3] / h:.6f}"
                for c, b in objs
                if c in idx
            ]
            lp = out_dir / "labels" / split / (Path(name).stem + ".txt")
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("\n".join(lines) + ("\n" if lines else ""))
            n += 1
        print(f"[export] {split}: {n} {'tiles' if t else 'images'}")
    yaml = [f"path: {out_dir.resolve()}"] + [f"{s}: images/{s}" for s in splits] + ["names:"]
    yaml += [f"  {i}: {c['name']}" for i, c in enumerate(cmap)]
    (out_dir / "data.yaml").write_text("\n".join(yaml) + "\n")
    (out_dir / "classes.json").write_text(json.dumps([{"index": i, "id": c["id"], "name": c["name"]} for i, c in enumerate(cmap)], indent=2))
    return out_dir / "data.yaml"


def to_coco_dir(splits: dict[str, str], images_dir, out_dir, tile=0, overlap=0.2, neg_keep=0.1, tile_splits=("train", "val"), seed=0):
    """Roboflow-style COCO folders (train/, valid/, test/) as RF-DETR expects."""
    out_dir = Path(out_dir)
    rename = {"val": "valid"}
    first = coco.load(next(iter(splits.values())))
    cmap = class_map(first)
    # RF-DETR wants contiguous ids; keep a map back to the original ids.
    cats = [{"id": i, "name": c["name"], "supercategory": "none"} for i, c in enumerate(cmap)]
    idx = {c["id"]: i for i, c in enumerate(cmap)}
    for split, path in splits.items():
        d = coco.load(path)
        t = tile if split in tile_splits else 0
        sd = out_dir / rename.get(split, split)
        images, anns = [], []
        for k, (name, obj, w, h, objs) in enumerate(_iter_samples(d, images_dir, t, overlap, neg_keep, seed)):
            _put(obj, sd / name)
            images.append({"id": k, "file_name": name, "width": w, "height": h})
            for c, b in objs:
                if c in idx:
                    anns.append({"id": len(anns), "image_id": k, "category_id": idx[c], "bbox": [round(v, 2) for v in b], "area": b[2] * b[3], "iscrowd": 0})
        coco.save({"images": images, "annotations": anns, "categories": cats}, sd / "_annotations.coco.json")
        print(f"[export] {split}: {len(images)} {'tiles' if t else 'images'}, {len(anns)} boxes")
    (out_dir / "classes.json").write_text(json.dumps([{"index": i, "id": c["id"], "name": c["name"]} for i, c in enumerate(cmap)], indent=2))
    return out_dir
