"""sobench command line. Run `sobench <command> -h` for options."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import coco


def cmd_inspect(a):
    d = coco.load_many(a.ann)
    key = coco.detect_group_key(d["images"])
    groups = Counter(coco.group_key(im, key) for im in d["images"])
    sizes = np.array([np.sqrt(max(0, x["bbox"][2] * x["bbox"][3])) for x in d["annotations"]])
    cats = {c["id"]: c["name"] for c in d["categories"]}
    print(f"images: {len(d['images'])}   objects: {len(d['annotations'])}")
    print("classes:", dict(Counter(cats.get(x["category_id"], x["category_id"]) for x in d["annotations"])))
    print(f"video key: {key or 'file name (no metadata key found)'}   videos: {len(groups)}")
    print("frames per video (min/median/max):", min(groups.values()), int(np.median(list(groups.values()))), max(groups.values()))
    print("example image record:", json.dumps(d["images"][0])[:400])
    if len(sizes):
        q = np.percentile(sizes, [1, 10, 25, 50, 75, 90])
        print("object size sqrt(area) px  p1/p10/p25/p50/p75/p90:", " / ".join(f"{v:.1f}" for v in q))
        for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, 1e9)):
            print(f"  {lo:>3}-{hi if hi < 1e9 else 'inf':>3} px: {100 * np.mean((sizes >= lo) & (sizes < hi)):5.1f}%")


def cmd_convert(a):
    from . import convert

    d = convert.visdrone(a.root, a.prefix)
    coco.save(d, a.out)
    print(f"[convert] {len(d['images'])} images, {len(d['annotations'])} boxes -> {a.out}")


def cmd_split(a):
    from . import split

    d = coco.load_many(a.ann)
    key = a.key
    if key == "hash":
        from . import leak

        if not a.images:
            raise SystemExit("--key hash needs --images")
        groups = leak.hash_groups(d, a.images, max_bits=a.max_bits)
        for im in d["images"]:
            im["hash_group"] = groups.get(im["id"], f"solo{im['id']}")
        print(f"[split] reconstructed {len(set(groups.values()))} sequences from near-duplicate frames")
        key = "hash_group"
    out, info = split.split(d, by=a.by, ratios=tuple(a.ratios), seed=a.seed, key=key)
    split.write(out, info, a.out)
    print(json.dumps(info, indent=2))


def cmd_leak(a):
    from . import leak

    res = leak.check(coco.load(a.train), coco.load(a.test), a.images, max_bits=a.max_bits)
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


def cmd_export(a):
    from . import export

    splits = dict(s.split("=", 1) for s in a.split)
    fn = export.to_yolo if a.format == "yolo" else export.to_coco_dir
    fn(splits, a.images, a.out, tile=a.tile, overlap=a.overlap, neg_keep=a.neg_keep)


def cmd_predict(a):
    from . import predict

    predict.run(
        a.gt, a.images, a.out, a.weights, backend=a.backend, mode=a.mode, imgsz=a.imgsz, tile=a.tile, overlap=a.overlap,
        conf=a.conf, classes_json=a.classes, name_map=json.loads(a.name_map) if a.name_map else None, device=a.device,
        rfdetr_variant=a.rfdetr_variant, limit=a.limit,
    )


def cmd_report(a):
    from . import report

    timing = a.timing or str(Path(a.preds).with_suffix(".timing.json"))
    report.build(a.gt, a.preds, a.out, a.images, score_thr=a.score_thr, name=a.name, timing_path=timing)
    print((Path(a.out) / "report.md").read_text())


def cmd_compare(a):
    from . import report

    print(report.compare(a.reports, a.out, a.labels))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sobench", description="Small-object detection benchmark and error analysis")
    sp = p.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("inspect", help="dataset stats: videos, classes, object-size distribution")
    s.add_argument("ann", nargs="+", help="COCO files; 'file.json:prefix/' prepends prefix to file names")
    s.set_defaults(fn=cmd_inspect)

    s = sp.add_parser("convert", help="convert another format to COCO (keeps the video id)")
    s.add_argument("root", help="folder with images/ and annotations/")
    s.add_argument("--format", choices=["visdrone"], default="visdrone")
    s.add_argument("--prefix", default="", help="prepended to file names, e.g. train/")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_convert)

    s = sp.add_parser("split", help="make train/val/test split by video (leak-free) or random (leaky)")
    s.add_argument("ann", nargs="+", help="COCO files, merged first; 'file.json:prefix/' prepends prefix to file names")
    s.add_argument("--by", choices=["video", "random"], default="video")
    s.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--key", default="auto", help="image field holding the video id (e.g. source.folder_name), "
                   "'auto', or 'hash' to rebuild sequences from near-duplicate frames when no video id exists")
    s.add_argument("--images", help="image root (needed for --key hash)")
    s.add_argument("--max-bits", type=int, default=16, help="--key hash: Hamming distance (of 256) linking two frames")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_split)

    s = sp.add_parser("leak", help="measure train/test leakage: shared videos and near-duplicate frames")
    s.add_argument("--train", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--images", help="image root; enables perceptual-hash near-duplicate check")
    s.add_argument("--max-bits", type=int, default=10, help="Hamming distance (of 256) counted as near-duplicate")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_leak)

    s = sp.add_parser("export", help="export splits to YOLO or COCO-folder format, optionally tiled")
    s.add_argument("--split", action="append", required=True, help="name=path.json, repeat (train=..., val=...)")
    s.add_argument("--images", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--format", choices=["yolo", "coco"], default="yolo")
    s.add_argument("--tile", type=int, default=0, help="tile size in px (0 = full frames)")
    s.add_argument("--overlap", type=float, default=0.2)
    s.add_argument("--neg-keep", type=float, default=0.1, help="fraction of empty tiles to keep")
    s.set_defaults(fn=cmd_export)

    s = sp.add_parser("predict", help="run a detector (full frame or sliced) and write COCO detections")
    s.add_argument("--gt", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--weights", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--backend", choices=["ultralytics", "rfdetr"], default="ultralytics")
    s.add_argument("--mode", choices=["full", "slice", "slice+full"], default="full")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--tile", type=int, default=640)
    s.add_argument("--overlap", type=float, default=0.2)
    s.add_argument("--conf", type=float, default=0.01, help="keep low for AP; the report applies the operating point")
    s.add_argument("--classes", help="classes.json from `sobench export`")
    s.add_argument("--name-map", help='JSON, e.g. \'{"person":"swimmer","boat":"boat"}\' for COCO-pretrained models')
    s.add_argument("--device")
    s.add_argument("--rfdetr-variant", default="base")
    s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_predict)

    s = sp.add_parser("report", help="size-bucketed metrics, charts and miss/false-alarm galleries")
    s.add_argument("--gt", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--images")
    s.add_argument("--score-thr", type=float, default=0.3)
    s.add_argument("--name")
    s.add_argument("--timing")
    s.set_defaults(fn=cmd_report)

    s = sp.add_parser("compare", help="compare several reports (table + recall-by-size chart)")
    s.add_argument("reports", nargs="+")
    s.add_argument("--labels", nargs="+")
    s.add_argument("--out", required=True, help="output path stem, e.g. results/comparison")
    s.set_defaults(fn=cmd_compare)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
