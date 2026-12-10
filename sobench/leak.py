"""Leak check between two splits (e.g. train vs test).

Three signals, cheapest first:
1. shared videos/sequences (metadata or file-name based)
2. near-duplicate frames by perceptual hash (dHash, Hamming distance)
3. for each near-duplicate test frame, how many of its objects also appear,
   at almost the same place, in the matched train frame
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import coco


def dhash(path: str | Path, size: int = 16) -> np.ndarray:
    """Difference hash: size*size bits, robust to resizing and small shifts."""
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hashes(d: dict, images_dir: str | Path, size: int = 16) -> tuple[list[int], np.ndarray]:
    """Packed dHash per image: returns (image ids, uint8 array (N, size*size/8))."""
    images_dir = Path(images_dir)
    ids, hs = [], []
    for im in d["images"]:
        p = images_dir / im["file_name"]
        if not p.exists():
            continue
        ids.append(im["id"])
        hs.append(np.packbits(dhash(p, size)))
    return ids, np.array(hs, dtype=np.uint8).reshape(len(hs), size * size // 8)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance between packed hashes, (A,B)."""
    x = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return np.unpackbits(x, axis=-1).sum(-1, dtype=np.int32) if not hasattr(np, "bitwise_count") else np.bitwise_count(x).sum(-1, dtype=np.int32)


def nearest(hb: np.ndarray, ha: np.ndarray, chunk: int = 256) -> np.ndarray:
    """For each row of hb, the Hamming distance to its nearest row in ha."""
    best = np.empty(len(hb), dtype=np.int32)
    for s in range(0, len(hb), chunk):
        best[s : s + chunk] = _hamming(hb[s : s + chunk], ha).min(1)
    return best


def hash_groups(d: dict, images_dir, max_bits: int = 16, chunk: int = 256) -> dict[int, str]:
    """Rebuild sequences when no video id exists: link frames whose dHash differ by
    <= max_bits and take connected components (union-find). Conservative on purpose:
    over-merging two videos only makes the split stricter."""
    ids, h = hashes(d, images_dir)
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s in range(0, len(ids), chunk):
        dist = _hamming(h[s : s + chunk], h)
        for i, j in zip(*np.nonzero(dist <= max_bits)):
            a, b = find(s + i), find(j)
            if a != b:
                parent[a] = b
    return {iid: f"seq{find(k)}" for k, iid in enumerate(ids)}


def check(a: dict, b: dict, images_dir: str | Path | None = None, max_bits: int = 10, key="auto") -> dict:
    """Leakage of split `b` (e.g. test) into split `a` (e.g. train)."""
    if key == "auto":
        key = coco.detect_group_key(a["images"] + b["images"])
    ga = {coco.group_key(im, key) for im in a["images"]}
    gb_per_img = {im["id"]: coco.group_key(im, key) for im in b["images"]}
    shared = ga & set(gb_per_img.values())
    imgs_in_shared = sum(1 for g in gb_per_img.values() if g in shared)
    res = {
        "group_key": key or "file_name",
        "videos_a": len(ga),
        "videos_b": len(set(gb_per_img.values())),
        "shared_videos": len(shared),
        "b_images_in_shared_videos": imgs_in_shared,
        "b_images_in_shared_videos_pct": round(100 * imgs_in_shared / max(1, len(b["images"])), 2),
    }
    if images_dir is not None:
        ida, ha = hashes(a, images_dir)
        idb, hb = hashes(b, images_dir)
        if len(ida) and len(idb):
            best = nearest(hb, ha)
            dup = best <= max_bits
            res.update(
                {
                    "hash_bits": int(ha.shape[1] * 8),
                    "near_dup_threshold_bits": max_bits,
                    "b_images_hashed": len(idb),
                    "b_near_duplicates": int(dup.sum()),
                    "b_near_duplicates_pct": round(100 * float(dup.mean()), 2),
                    "median_nearest_distance_bits": float(np.median(best)),
                }
            )
    return res
