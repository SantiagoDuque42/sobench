"""COCO loading helpers and the 'which video does this frame come from' logic.

SeaDronesSee frames are sampled from drone videos, so consecutive frames are
near-duplicates. Any split that does not keep a whole video on one side leaks.
`group_key` works out a video/sequence id per image from whatever metadata the
annotation file carries, with a file-name fallback.
"""
from __future__ import annotations

import copy
import json
import re
from collections import defaultdict
from pathlib import Path

# Keys tried, in order, to find the video / sequence an image belongs to.
# Dotted paths look inside nested dicts (e.g. image["source"]["folder_name"]).
GROUP_KEYS = (
    "video_id",
    "video",
    "sequence_id",
    "source.video",
    "source.folder_name",
    "source.video_name",
    "meta.video",
)


def load(path: str | Path) -> dict:
    with open(path) as f:
        d = json.load(f)
    for k in ("images", "annotations", "categories"):
        d.setdefault(k, [])
    return d


def save(d: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f)


def _get(d: dict, dotted: str):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


GENERIC_DIRS = {"train", "val", "valid", "validation", "test", "images", "imgs", ".", ""}

_FRAME_SUFFIX = re.compile(r"[_\-. ]?(frame)?[_\-]?\d+$", re.IGNORECASE)


def filename_group(file_name: str) -> str:
    """Fallback: strip directories, extension and a trailing frame number.

    'DJI_0057/DJI_0057_000123.jpg' -> 'DJI_0057' ; 'seq3_frame0042.png' -> 'seq3'.
    If the file sits in a sub-folder, the folder is used.
    """
    p = Path(file_name)
    parents = [q for q in p.parent.parts if q.lower() not in GENERIC_DIRS]
    if parents:
        return "/".join(parents)
    stem = p.stem
    base = _FRAME_SUFFIX.sub("", stem)
    return base or stem


def detect_group_key(images: list[dict]) -> str | None:
    """Return the first metadata key that gives >1 distinct value, else None."""
    for key in GROUP_KEYS:
        vals = [_get(im, key) for im in images]
        if all(v is not None for v in vals) and len({str(v) for v in vals}) > 1:
            return key
    return None


def group_key(im: dict, key: str | None) -> str:
    if key is not None:
        v = _get(im, key)
        if v is not None:
            return str(v)
    return filename_group(im["file_name"])


def frame_index(im: dict) -> int | None:
    for key in ("frame_no", "frame_id", "frame", "source.frame_no", "meta.frame_no"):
        v = _get(im, key)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    m = re.search(r"(\d+)$", Path(im["file_name"]).stem)
    return int(m.group(1)) if m else None


def load_many(specs: list[str]) -> dict:
    """Load and merge 'path.json' or 'path.json:prefix/' specs. The prefix is
    prepended to every file_name so images from several folders share one root,
    e.g. annotations/instances_train.json:train/ annotations/instances_val.json:val/"""
    ds = []
    for spec in specs:
        if ".json:" in spec:
            path, prefix = spec.split(".json:", 1)
            path += ".json"
        else:
            path, prefix = spec, ""
        d = load(path)
        if prefix:
            for im in d["images"]:
                im["file_name"] = prefix + im["file_name"]
        ds.append(d)
    return merge(ds) if len(ds) > 1 else ds[0]


def merge(datasets: list[dict]) -> dict:
    """Merge COCO dicts (e.g. official train + val). Image and ann ids are re-numbered."""
    out = {"images": [], "annotations": [], "categories": copy.deepcopy(datasets[0]["categories"])}
    cat_names = {c["id"]: c["name"] for c in out["categories"]}
    seen_files: set[str] = set()
    img_id = ann_id = 1
    for d in datasets:
        if {c["id"]: c["name"] for c in d["categories"]} != cat_names:
            raise ValueError("category lists differ between files")
        remap = {}
        for im in d["images"]:
            if im["file_name"] in seen_files:
                continue  # same frame listed twice
            seen_files.add(im["file_name"])
            new = dict(im)
            remap[im["id"]] = new["id"] = img_id
            img_id += 1
            out["images"].append(new)
        for a in d["annotations"]:
            if a["image_id"] not in remap:
                continue
            new = dict(a)
            new["image_id"] = remap[a["image_id"]]
            new["id"] = ann_id
            ann_id += 1
            out["annotations"].append(new)
    return out


def subset(d: dict, image_ids: set[int]) -> dict:
    return {
        **{k: v for k, v in d.items() if k not in ("images", "annotations")},
        "images": [im for im in d["images"] if im["id"] in image_ids],
        "annotations": [a for a in d["annotations"] if a["image_id"] in image_ids],
    }


def anns_by_image(d: dict) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = defaultdict(list)
    for a in d["annotations"]:
        out[a["image_id"]].append(a)
    return out


def ignore_category_ids(d: dict, names=("ignored", "ignore", "ignored_regions")) -> set[int]:
    return {c["id"] for c in d["categories"] if c["name"].lower() in names}
