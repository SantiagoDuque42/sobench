"""Turn GT + predictions into a report folder: metrics.json, report.md, charts, galleries."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import coco, metrics


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x}"


def build(
    gt_path,
    pred_path,
    out_dir,
    images_dir=None,
    score_thr=0.3,
    name=None,
    timing_path=None,
    gallery_n=48,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = coco.load(gt_path)
    preds = json.load(open(pred_path))
    name = name or Path(pred_path).stem

    res = {
        "name": name,
        "gt": str(gt_path),
        "preds": str(pred_path),
        "n_images": len(gt["images"]),
        "iou": metrics.evaluate(gt, preds, iou_thrs=tuple(np.round(np.arange(0.5, 0.96, 0.05), 2)), score_thr=score_thr),
        "centre": metrics.evaluate(gt, preds, match="centre", score_thr=score_thr),
        "agnostic_centre": metrics.evaluate(gt, preds, match="centre", score_thr=score_thr, class_agnostic=True),
    }
    if timing_path and Path(timing_path).exists():
        res["timing"] = json.load(open(timing_path))
    (out_dir / "metrics.json").write_text(json.dumps(res, indent=2, default=float))

    md = [f"# {name}", "", f"Images: {res['n_images']}  ·  operating point: score ≥ {score_thr}", ""]
    if "timing" in res:
        t = res["timing"]
        md.append(f"Inference: {t.get('ms_per_image', float('nan')):.1f} ms/image on {t.get('device','?')} ({t.get('mode','?')})\n")
    md += ["## By object size (all classes, macro over classes)", ""]
    md += ["| size | #GT | AP50 | AP50:95 | recall@op | precision@op | alert recall (centre hit, any class) |", "|---|---|---|---|---|---|---|"]
    macro = res["iou"].get("macro") or {b: v for b, v in res["iou"]["per_class"]["all_classes"].items()}
    ag = res["agnostic_centre"]["per_class"]["all_classes"]
    # micro recall/precision at operating point: sum over classes
    for b in macro:
        rows = [res["iou"]["per_class"][c][b] for c in res["iou"]["per_class"]]
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        ngt = sum(r["n_gt"] for r in rows)
        rec = tp / ngt if ngt else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        md.append(
            f"| {b} | {ngt} | {_fmt(macro[b].get('AP@0.5'))} | {_fmt(macro[b].get('AP@[0.5:0.95]'))} | "
            f"{_fmt(rec)} | {_fmt(prec)} | {_fmt(ag[b]['recall'])} |"
        )
    md += ["", "## By class (AP50 per size bucket)", ""]
    classes = list(res["iou"]["per_class"])
    buckets = list(res["iou"]["per_class"][classes[0]])
    md += ["| class | " + " | ".join(buckets) + " |", "|---" * (len(buckets) + 1) + "|"]
    for c in classes:
        cells = []
        for b in buckets:
            r = res["iou"]["per_class"][c][b]
            cells.append(f"{_fmt(r['AP@0.5'])} (n={r['n_gt']})" if r["n_gt"] else "–")
        md.append(f"| {c} | " + " | ".join(cells) + " |")
    md += [
        "",
        "AP numbers are percentages. 'recall@op' / 'precision@op' use IoU ≥ 0.5 at the score threshold above.",
        "'Alert recall' counts an object as found when any detection's centre lands on it, whatever the class,",
        "which is what matters when the output is an alert rather than a box.",
    ]

    _plot_recall_by_size(res, out_dir / "recall_by_size.png", name)
    if images_dir:
        fns = metrics.false_negatives(gt, preds, score_thr=score_thr)
        fns.sort(key=lambda a: a["bbox"][2] * a["bbox"][3])
        gallery(gt, fns[:gallery_n], images_dir, out_dir / "false_negatives_smallest.jpg", "Missed objects (smallest first)")
        fps = metrics.false_positives(gt, preds, score_thr=score_thr)
        fps.sort(key=lambda p: -p["score"])
        gallery(gt, fps[:gallery_n], images_dir, out_dir / "false_positives_top.jpg", "Most confident false alarms")
        md += ["", "## Galleries", "", "![misses](false_negatives_smallest.jpg)", "", "![false alarms](false_positives_top.jpg)"]
        res["n_fn_at_op"] = len(fns)
        res["n_fp_at_op"] = len(fps)
    md += ["", "![recall by size](recall_by_size.png)"]
    (out_dir / "report.md").write_text("\n".join(md) + "\n")
    return res


def _plot_recall_by_size(res, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pc = res["iou"]["per_class"]
    buckets = [b for b in next(iter(pc.values())) if b != "all"]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
    vals_iou, vals_ctr, ns = [], [], []
    for b in buckets:
        rows = [pc[c][b] for c in pc]
        ngt = sum(r["n_gt"] for r in rows)
        ns.append(ngt)
        vals_iou.append(sum(r["tp"] for r in rows) / ngt if ngt else np.nan)
        vals_ctr.append(res["agnostic_centre"]["per_class"]["all_classes"][b]["recall"])
    x = np.arange(len(buckets))
    ax.bar(x - 0.2, vals_iou, 0.4, label="box found (IoU≥0.5, right class)", color="#2a6f97")
    ax.bar(x + 0.2, vals_ctr, 0.4, label="alert (centre hit, any class)", color="#a9d6e5")
    ax.set_xticks(x, [f"{b}\nn={n}" for b, n in zip(buckets, ns)], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall at operating point")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def gallery(gt, items, images_dir, path, title, cell=96, cols=8, context=3.0):
    """Crop each box with context, upscale, draw the box. Works for GT anns or preds."""
    from PIL import Image, ImageDraw

    if not items:
        return
    ims = {im["id"]: im for im in gt["images"]}
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * cell + 18), "white")
    ImageDraw.Draw(sheet).text((4, 3), title, fill="black")
    cache = {}
    for k, it in enumerate(items):
        im = ims[it["image_id"]]
        if im["file_name"] not in cache:
            if len(cache) > 32:
                cache.clear()
            cache[im["file_name"]] = Image.open(Path(images_dir) / im["file_name"]).convert("RGB")
        img = cache[im["file_name"]]
        x, y, w, h = it["bbox"]
        side = max(24.0, context * max(w, h))
        cx, cy = x + w / 2, y + h / 2
        box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
        crop = img.crop(box).resize((cell - 4, cell - 4), Image.NEAREST)
        s = (cell - 4) / side
        d = ImageDraw.Draw(crop)
        d.rectangle([(x - box[0]) * s, (y - box[1]) * s, (x - box[0] + w) * s, (y - box[1] + h) * s], outline=(255, 60, 60))
        d.text((2, 1), f"{math.sqrt(w*h):.0f}px", fill=(255, 255, 0))
        sheet.paste(crop, ((k % cols) * cell + 2, (k // cols) * cell + 20))
    sheet.save(path, quality=90)


def compare(report_dirs, out_path, labels=None):
    """Side-by-side table + recall-by-size chart for several reports."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = [json.load(open(Path(d) / "metrics.json")) for d in report_dirs]
    labels = labels or [r["name"] for r in reps]
    pc0 = reps[0]["iou"]["per_class"]
    buckets = list(next(iter(pc0.values())))

    def _n(r, b):
        return sum(r["iou"]["per_class"][c][b]["n_gt"] for c in r["iou"]["per_class"])

    buckets = [b for b in buckets if b == "all" or any(_n(r, b) for r in reps)]

    def micro_recall(r, b):
        rows = [r["iou"]["per_class"][c][b] for c in r["iou"]["per_class"]]
        n = sum(x["n_gt"] for x in rows)
        return sum(x["tp"] for x in rows) / n if n else float("nan")

    def macro_ap(r, b, k="AP@0.5"):
        m = r["iou"].get("macro") or {bb: r["iou"]["per_class"]["all_classes"][bb] for bb in buckets}
        return m[b].get(k, float("nan"))

    lines = ["| method | AP50 all | AP50:95 all | " + " | ".join(f"recall {b}" for b in buckets[1:]) + " | ms/img |"]
    lines.append("|---" * (len(buckets) + 3) + "|")
    for lab, r in zip(labels, reps):
        ms = r.get("timing", {}).get("ms_per_image")
        lines.append(
            f"| {lab} | {_fmt(macro_ap(r, 'all'))} | {_fmt(macro_ap(r, 'all', 'AP@[0.5:0.95]'))} | "
            + " | ".join(_fmt(micro_recall(r, b)) for b in buckets[1:])
            + (f" | {ms:.0f} |" if ms is not None else " | – |")
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
    x = np.arange(len(buckets) - 1)
    w = 0.8 / len(reps)
    palette = ["#adb5bd", "#89c2d9", "#468faf", "#2a6f97", "#013a63", "#e76f51"]
    for i, (lab, r) in enumerate(zip(labels, reps)):
        ax.bar(x + (i - (len(reps) - 1) / 2) * w, [micro_recall(r, b) for b in buckets[1:]], w, label=lab, color=palette[i % len(palette)])
    ax.set_xticks(x, buckets[1:])
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall @ IoU 0.5, operating point")
    ax.set_xlabel("object size (sqrt of box area)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path.with_suffix(".png"))
    plt.close(fig)
    return "\n".join(lines)
