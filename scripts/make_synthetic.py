"""Synthetic 'drone over sea' dataset for smoke tests. NOT a benchmark.

Each 'video' is a fixed sea texture with objects drifting a few pixels per frame,
so consecutive frames are near-duplicates, exactly like real drone footage.
That makes it useful for checking that the split / leak / tiling / evaluation
pipeline behaves, without downloading anything.

Usage: python scripts/make_synthetic.py OUT_DIR [--videos 12] [--frames 15] [--w 1280] [--h 720]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CATS = [
    {"id": 0, "name": "ignored"},
    {"id": 1, "name": "swimmer"},
    {"id": 2, "name": "boat"},
    {"id": 5, "name": "buoy"},
]


def sea(w, h, rng):
    base = np.array([rng.randint(10, 40), rng.randint(60, 100), rng.randint(100, 150)], dtype=np.float32)
    n = np.zeros((h, w), np.float32)
    for scale, amp in ((64, 18), (16, 10), (4, 6)):
        small = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 1, (h // scale + 2, w // scale + 2)).astype(np.float32)
        n += amp * np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))
    img = np.clip(base[None, None, :] + n[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def draw_obj(d, cls, x, y, s, rng):
    if cls == 1:  # swimmer: dark head with light splash ring
        d.ellipse([x - s * 0.9, y - s * 0.6, x + s * 0.9, y + s * 0.6], fill=(200, 215, 225))
        d.ellipse([x - s * 0.35, y - s * 0.35, x + s * 0.35, y + s * 0.35], fill=(60, 40, 30))
        return [x - s * 0.9, y - s * 0.6, 1.8 * s, 1.2 * s]
    if cls == 2:  # boat: white hull, darker cabin
        L, W = s, s * 0.4
        d.rectangle([x - L / 2, y - W / 2, x + L / 2, y + W / 2], fill=(235, 235, 235))
        d.rectangle([x - L / 8, y - W / 4, x + L / 8, y + W / 4], fill=(90, 90, 100))
        return [x - L / 2, y - W / 2, L, W]
    # buoy: orange disc
    d.ellipse([x - s / 2, y - s / 2, x + s / 2, y + s / 2], fill=(250, 120, 20))
    return [x - s / 2, y - s / 2, s, s]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--videos", type=int, default=12)
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--w", type=int, default=1280)
    p.add_argument("--h", type=int, default=720)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for v in range(a.videos):
        bg = sea(a.w, a.h, rng)
        objs = []
        for _ in range(rng.randint(4, 10)):
            cls = rng.choices([1, 2, 5], weights=[6, 2, 2])[0]
            size = {1: rng.uniform(3, 14), 2: rng.uniform(18, 70), 5: rng.uniform(4, 10)}[cls]
            objs.append([cls, rng.uniform(40, a.w - 40), rng.uniform(40, a.h - 40), size, rng.uniform(-3, 3), rng.uniform(-3, 3)])
        glints = [(rng.uniform(0, a.w), rng.uniform(0, a.h)) for _ in range(rng.randint(5, 25))]
        ign = [rng.uniform(0, a.w - 120), rng.uniform(0, a.h - 80), 120, 80] if rng.random() < 0.3 else None
        for f in range(a.frames):
            img = bg.copy()
            d = ImageDraw.Draw(img)
            for gx, gy in glints:  # sun glints: classic false-alarm source
                r = rng.uniform(1, 3)
                d.ellipse([gx - r, gy - r, gx + r, gy + r], fill=(255, 255, 250))
            iid = len(images) + 1
            fn = f"vid{v:03d}/frame_{f:05d}.jpg"
            for o in objs:
                cls, x, y, s = o[0], o[1] + o[4] * f, o[2] + o[5] * f, o[3]
                if not (10 < x < a.w - 10 and 10 < y < a.h - 10):
                    continue
                bb = draw_obj(d, cls, x, y, s, rng)
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cls, "bbox": [round(b, 2) for b in bb], "area": bb[2] * bb[3], "iscrowd": 0})
            if ign:
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 0, "bbox": ign, "area": ign[2] * ign[3], "iscrowd": 0})
            img = img.filter(ImageFilter.GaussianBlur(0.6))
            (out / "images" / fn).parent.mkdir(parents=True, exist_ok=True)
            img.save(out / "images" / fn, quality=92)
            images.append({"id": iid, "file_name": fn, "width": a.w, "height": a.h, "source": {"folder_name": f"vid{v:03d}", "frame_no": f}})
    json.dump({"images": images, "annotations": anns, "categories": CATS}, open(out / "annotations.json", "w"))
    print(f"{len(images)} images, {len(anns)} annotations -> {out}")


if __name__ == "__main__":
    main()
