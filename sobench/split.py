"""Leak-free (group-by-video) and naive (random-frame) train/val/test splits."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

from . import coco


def split(
    d: dict,
    by: str = "video",
    ratios=(0.7, 0.15, 0.15),
    seed: int = 0,
    key: str | None = "auto",
) -> tuple[dict[str, dict], dict]:
    """Return ({'train': coco, 'val': coco, 'test': coco}, info).

    by='video'  : whole videos go to one split (balanced on #objects, not #videos).
    by='random' : frames shuffled independently - the common, leaky default.
    """
    if abs(sum(ratios) - 1) > 1e-6:
        raise ValueError("ratios must sum to 1")
    names = ("train", "val", "test")
    rng = random.Random(seed)
    if key == "auto":
        key = coco.detect_group_key(d["images"])
    groups: dict[str, list[int]] = defaultdict(list)
    for im in d["images"]:
        groups[coco.group_key(im, key)].append(im["id"])

    assign: dict[int, str] = {}
    if by == "random":
        ids = [im["id"] for im in d["images"]]
        rng.shuffle(ids)
        n = len(ids)
        c1, c2 = int(ratios[0] * n), int((ratios[0] + ratios[1]) * n)
        for i, iid in enumerate(ids):
            assign[iid] = names[0] if i < c1 else names[1] if i < c2 else names[2]
    elif by == "video":
        # Greedy: shuffle videos, then put each one in the split that is furthest
        # below its target share of annotated objects. Keeps class/size mix sane
        # even when videos differ a lot in length.
        n_obj = Counter(a["image_id"] for a in d["annotations"])
        weight = {g: sum(n_obj[i] for i in ids) + len(ids) for g, ids in groups.items()}
        total = sum(weight.values())
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: -weight[g])  # big videos first, ties stay shuffled
        filled = {n: 0.0 for n in names}
        for g in order:
            deficit = {n: ratios[i] * total - filled[n] for i, n in enumerate(names)}
            target = max(names, key=lambda n: deficit[n])
            filled[target] += weight[g]
            for iid in groups[g]:
                assign[iid] = target
    else:
        raise ValueError(f"unknown split mode {by!r}")

    out = {n: coco.subset(d, {i for i, s in assign.items() if s == n}) for n in names}
    info = {
        "mode": by,
        "seed": seed,
        "group_key": key or "file_name",
        "n_groups": len(groups),
        "splits": {
            n: {
                "images": len(out[n]["images"]),
                "objects": len(out[n]["annotations"]),
                "videos": len({coco.group_key(im, key) for im in out[n]["images"]}),
            }
            for n in names
        },
    }
    return out, info


def write(out: dict[str, dict], info: dict, out_dir: str | Path) -> None:
    import json

    out_dir = Path(out_dir)
    for n, d in out.items():
        coco.save(d, out_dir / f"{n}.json")
    (out_dir / "split_info.json").write_text(json.dumps(info, indent=2))
