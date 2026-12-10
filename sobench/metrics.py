"""Size-aware detection metrics.

Why not only pycocotools mAP?
* COCO's 'small' bucket is everything under 32x32 px. In drone/maritime data
  most objects are small, so the interesting split is *inside* that bucket.
* IoU 0.5 is brutal for a 6 px box: one pixel of offset can halve the IoU.
  For alerting use-cases (a swimmer was found, yes/no) a centre-hit match is
  reported next to IoU matching.

Conventions
* Object size = sqrt(w*h) of the ground-truth box, in original-image pixels.
* Buckets default to <8, 8-16, 16-32, 32-64, >=64 px.
* Per-bucket AP follows COCO's rule: GTs outside the bucket are 'ignore',
  detections matched to them are dropped, unmatched detections are counted
  only if their own size falls in the bucket.
* Ground-truth boxes of an 'ignored' category (SeaDronesSee has one) are ignore
  regions: detections whose centre falls inside them are dropped.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import coco

DEFAULT_BUCKETS = ((0, 8), (8, 16), (16, 32), (32, 64), (64, float("inf")))


def bucket_name(lo, hi) -> str:
    if hi == float("inf"):
        return f">={lo:g}px"
    return f"{lo:g}-{hi:g}px" if lo > 0 else f"<{hi:g}px"


def iou_matrix(d: np.ndarray, g: np.ndarray) -> np.ndarray:
    """IoU between xywh boxes, shapes (D,4),(G,4) -> (D,G)."""
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    dx2, dy2 = d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    gx2, gy2 = g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]
    iw = np.clip(np.minimum(dx2[:, None], gx2[None]) - np.maximum(d[:, None, 0], g[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(dy2[:, None], gy2[None]) - np.maximum(d[:, None, 1], g[None, :, 1]), 0, None)
    inter = iw * ih
    union = (d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None] - inter
    return inter / np.maximum(union, 1e-9)


def centre_hit_matrix(d: np.ndarray, g: np.ndarray, min_radius: float = 4.0) -> np.ndarray:
    """1 - normalised centre distance where a detection centre lands inside the GT
    box (grown to at least `min_radius` px each side), else 0. Used as a score so
    the greedy matcher prefers the closest centre."""
    if len(d) == 0 or len(g) == 0:
        return np.zeros((len(d), len(g)))
    dc = d[:, :2] + d[:, 2:] / 2
    gc = g[:, :2] + g[:, 2:] / 2
    half = np.maximum(g[:, 2:] / 2, min_radius)
    off = np.abs(dc[:, None, :] - gc[None, :, :]) / half[None]
    inside = (off <= 1).all(-1)
    dist = np.sqrt((off**2).sum(-1)) / np.sqrt(2)
    return np.where(inside, 1.0 - 0.999 * dist, 0.0)


@dataclass
class _ImgEval:
    scores: np.ndarray  # (D,)
    det_size: np.ndarray  # (D,)
    det_match: np.ndarray  # (D,) index of matched GT or -1
    det_ignore_region: np.ndarray  # (D,) bool, inside an ignore region
    gt_size: np.ndarray  # (G,)
    gt_match_score: np.ndarray  # (G,) score of matching det or -inf


def _match(dets, gts, thr, mode):
    """Greedy COCO-style matching inside one image and class."""
    order = np.argsort(-dets["score"], kind="stable")
    db = dets["box"][order]
    gb = gts["box"]
    sim = iou_matrix(db, gb) if mode == "iou" else centre_hit_matrix(db, gb)
    det_match = np.full(len(db), -1)
    gt_taken = np.zeros(len(gb), dtype=bool)
    for i in range(len(db)):
        if len(gb) == 0:
            break
        s = np.where(gt_taken, -1, sim[i])
        j = int(np.argmax(s))
        if s[j] >= thr and s[j] > 0:
            det_match[i] = j
            gt_taken[j] = True
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return det_match[inv]


def _in_regions(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    if len(boxes) == 0 or len(regions) == 0:
        return np.zeros(len(boxes), dtype=bool)
    c = boxes[:, :2] + boxes[:, 2:] / 2
    r = regions
    inside = (
        (c[:, None, 0] >= r[None, :, 0])
        & (c[:, None, 0] <= r[None, :, 0] + r[None, :, 2])
        & (c[:, None, 1] >= r[None, :, 1])
        & (c[:, None, 1] <= r[None, :, 1] + r[None, :, 3])
    )
    return inside.any(1)


def _ap(scores, tp, n_gt) -> float:
    """101-point interpolated AP (COCO)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tp = tp[o].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def evaluate(
    gt: dict,
    preds: list[dict],
    buckets=DEFAULT_BUCKETS,
    iou_thrs=(0.5,),
    score_thr: float = 0.3,
    match: str = "iou",
    class_agnostic: bool = False,
) -> dict:
    """Return nested dict of metrics. `match` is 'iou' or 'centre'.

    For match='centre', iou_thrs is ignored (a centre hit is binary).
    """
    ign_cats = coco.ignore_category_ids(gt)
    cats = [c for c in gt["categories"] if c["id"] not in ign_cats]
    cat_name = {c["id"]: c["name"] for c in cats}
    img_ids = {im["id"] for im in gt["images"]}

    g_by = defaultdict(list)
    regions = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in ign_cats or a.get("iscrowd", 0):
            regions[a["image_id"]].append(a["bbox"])
        elif a["category_id"] in cat_name:
            c = -1 if class_agnostic else a["category_id"]
            g_by[(a["image_id"], c)].append(a["bbox"])
    d_by = defaultdict(list)
    for p in preds:
        if p["image_id"] not in img_ids or p["category_id"] in ign_cats:
            continue
        if not class_agnostic and p["category_id"] not in cat_name:
            continue
        c = -1 if class_agnostic else p["category_id"]
        d_by[(p["image_id"], c)].append((p["bbox"], p["score"]))

    class_ids = [-1] if class_agnostic else list(cat_name)
    thrs = list(iou_thrs) if match == "iou" else [0.0]
    out: dict = {"match": match, "score_thr": score_thr, "iou_thrs": thrs if match == "iou" else None}
    per_class = {}
    # accumulate per (class, thr): list of _ImgEval
    acc: dict = defaultdict(list)
    for c in class_ids:
        for iid in img_ids:
            gb = np.array(g_by.get((iid, c), []), dtype=float).reshape(-1, 4)
            dl = d_by.get((iid, c), [])
            db = np.array([b for b, _ in dl], dtype=float).reshape(-1, 4)
            ds = np.array([s for _, s in dl], dtype=float)
            if len(gb) == 0 and len(db) == 0:
                continue
            reg = np.array(regions.get(iid, []), dtype=float).reshape(-1, 4)
            in_reg = _in_regions(db, reg)
            for t in thrs:
                dm = _match({"box": db, "score": ds}, {"box": gb}, t, match)
                gms = np.full(len(gb), -np.inf)
                for k, j in enumerate(dm):
                    if j >= 0:
                        gms[j] = ds[k]
                acc[(c, t)].append(
                    _ImgEval(
                        scores=ds,
                        det_size=np.sqrt(np.clip(db[:, 2] * db[:, 3], 0, None)),
                        det_match=dm,
                        det_ignore_region=in_reg & (dm < 0),
                        gt_size=np.sqrt(np.clip(gb[:, 2] * gb[:, 3], 0, None)),
                        gt_match_score=gms,
                    )
                )

    bucket_list = [("all", 0, float("inf"))] + [(bucket_name(lo, hi), lo, hi) for lo, hi in buckets]
    for c in class_ids:
        cname = "all_classes" if c == -1 else cat_name[c]
        per_class[cname] = {}
        for bname, lo, hi in bucket_list:
            row = {}
            aps = []
            for t in thrs:
                evs = acc.get((c, t), [])
                sc, tp, n_gt, n_tp_op, n_fp_op = [], [], 0, 0, 0
                for e in evs:
                    g_in = (e.gt_size >= lo) & (e.gt_size < hi)
                    n_gt += int(g_in.sum())
                    n_tp_op += int((g_in & (e.gt_match_score >= score_thr)).sum())
                    matched = e.det_match >= 0
                    matched_in = np.zeros(len(e.scores), dtype=bool)
                    matched_in[matched] = g_in[e.det_match[matched]]
                    d_in = (e.det_size >= lo) & (e.det_size < hi)
                    keep = matched_in | (~matched & d_in & ~e.det_ignore_region)
                    sc.append(e.scores[keep])
                    tp.append(matched_in[keep])
                    n_fp_op += int((keep & ~matched_in & (e.scores >= score_thr)).sum())
                sc = np.concatenate(sc) if sc else np.zeros(0)
                tp = np.concatenate(tp) if tp else np.zeros(0, dtype=bool)
                aps.append(_ap(sc, tp, n_gt))
                if t == thrs[0]:
                    row.update(
                        n_gt=n_gt,
                        recall=(n_tp_op / n_gt) if n_gt else float("nan"),
                        precision=(n_tp_op / (n_tp_op + n_fp_op)) if (n_tp_op + n_fp_op) else float("nan"),
                        tp=n_tp_op,
                        fp=n_fp_op,
                        fn=n_gt - n_tp_op,
                    )
            row[f"AP@{thrs[0]:g}" if match == "iou" else "AP@centre"] = aps[0]
            if match == "iou" and len(thrs) > 1:
                row[f"AP@[{thrs[0]:g}:{thrs[-1]:g}]"] = float(np.nanmean(aps)) if not all(np.isnan(aps)) else float("nan")
            per_class[cname][bname] = row
    out["per_class"] = per_class
    # macro over classes, per bucket
    if not class_agnostic and len(class_ids) > 1:
        macro = {}
        for bname, _, _ in bucket_list:
            rows = [per_class[cat_name[c]][bname] for c in class_ids]
            keys = [k for k in rows[0] if k.startswith("AP")]
            macro[bname] = {
                k: float(np.nanmean([r[k] for r in rows])) if any(r["n_gt"] for r in rows) else float("nan")
                for k in keys
            }
            macro[bname]["n_gt"] = int(sum(r["n_gt"] for r in rows))
        out["macro"] = macro
    return out


def false_negatives(gt: dict, preds: list[dict], score_thr=0.3, iou_thr=0.5, match="iou") -> list[dict]:
    """GT annotations not found at the operating point (class-aware)."""
    ign = coco.ignore_category_ids(gt)
    keep_preds = [p for p in preds if p["score"] >= score_thr]
    d_by = defaultdict(list)
    for p in keep_preds:
        d_by[(p["image_id"], p["category_id"])].append(p)
    g_by = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] not in ign and not a.get("iscrowd", 0):
            g_by[(a["image_id"], a["category_id"])].append(a)
    fns = []
    for k, gl in g_by.items():
        dl = d_by.get(k, [])
        db = np.array([p["bbox"] for p in dl], dtype=float).reshape(-1, 4)
        ds = np.array([p["score"] for p in dl], dtype=float)
        gb = np.array([a["bbox"] for a in gl], dtype=float).reshape(-1, 4)
        dm = _match({"box": db, "score": ds}, {"box": gb}, iou_thr if match == "iou" else 0.0, match)
        hit = set(int(j) for j in dm if j >= 0)
        fns += [a for j, a in enumerate(gl) if j not in hit]
    return fns


def false_positives(gt: dict, preds: list[dict], score_thr=0.3, iou_thr=0.5) -> list[dict]:
    """Detections above threshold that match no GT of their class and are not in ignore regions."""
    ign = coco.ignore_category_ids(gt)
    g_by = defaultdict(list)
    regions = defaultdict(list)
    for a in gt["annotations"]:
        if a["category_id"] in ign or a.get("iscrowd", 0):
            regions[a["image_id"]].append(a["bbox"])
        else:
            g_by[(a["image_id"], a["category_id"])].append(a["bbox"])
    d_by = defaultdict(list)
    for p in preds:
        if p["score"] >= score_thr:
            d_by[(p["image_id"], p["category_id"])].append(p)
    fps = []
    for k, dl in d_by.items():
        db = np.array([p["bbox"] for p in dl], dtype=float).reshape(-1, 4)
        ds = np.array([p["score"] for p in dl], dtype=float)
        gb = np.array(g_by.get(k, []), dtype=float).reshape(-1, 4)
        dm = _match({"box": db, "score": ds}, {"box": gb}, iou_thr, "iou")
        reg = np.array(regions.get(k[0], []), dtype=float).reshape(-1, 4)
        in_reg = _in_regions(db, reg)
        fps += [p for p, j, r in zip(dl, dm, in_reg) if j < 0 and not r]
    return fps
