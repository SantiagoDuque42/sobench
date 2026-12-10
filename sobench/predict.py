"""Run a detector over a COCO split and write COCO-format detections + timing.

Backends: 'ultralytics' (YOLO / RT-DETR .pt or .onnx) and 'rfdetr'.
Modes:
  full        - whole frame resized to --imgsz (what most teams do)
  slice       - overlapping tiles at native resolution, merged with class-wise NMS
  slice+full  - both, merged (SAHI's default: tiles for small, full frame for large)
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import coco
from .export import tile_windows


class _Backend:
    names: dict[int, str]

    def __call__(self, img: Image.Image, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return xyxy (N,4), scores (N,), class indices (N,) in model space."""
        raise NotImplementedError


class UltralyticsBackend(_Backend):
    def __init__(self, weights, imgsz, device=None):
        from ultralytics import YOLO

        self.m = YOLO(weights)
        self.imgsz = imgsz
        self.device = device
        self.names = dict(self.m.names)

    def __call__(self, img, conf):
        r = self.m.predict(img, imgsz=self.imgsz, conf=conf, verbose=False, device=self.device, max_det=1000)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)


class RFDETRBackend(_Backend):
    def __init__(self, weights, variant="base", imgsz=None, classes=None):
        import rfdetr

        cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "base": "RFDETRBase", "medium": "RFDETRMedium", "large": "RFDETRLarge"}[variant]
        kw = {"pretrain_weights": weights} if weights else {}
        if imgsz:
            kw["resolution"] = imgsz
        self.m = getattr(rfdetr, cls)(**kw)
        try:
            self.m.optimize_for_inference()
        except Exception:
            pass
        self.names = {c["index"]: c["name"] for c in classes} if classes else {}

    def __call__(self, img, conf):
        d = self.m.predict(img, threshold=conf)
        return d.xyxy, d.confidence, d.class_id.astype(int)


def _nms(boxes, scores, cls, iou=0.5):
    if len(boxes) == 0:
        return boxes, scores, cls
    import torch
    from torchvision.ops import batched_nms

    keep = batched_nms(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32), torch.as_tensor(cls), iou).numpy()
    return boxes[keep], scores[keep], cls[keep]


def infer_image(backend, img, mode="full", tile=640, overlap=0.2, conf=0.01, nms_iou=0.5):
    W, H = img.size
    parts = []
    if mode in ("full", "slice+full"):
        parts.append(backend(img, conf))
    if mode in ("slice", "slice+full"):
        for x0, y0, x1, y1 in tile_windows(W, H, tile, overlap):
            b, s, c = backend(img.crop((x0, y0, x1, y1)), conf)
            if len(b):
                b = b + np.array([x0, y0, x0, y0])
                # drop boxes cut by an inner tile edge; the neighbouring tile sees them whole
                edge = 2
                cut = ((b[:, 0] <= x0 + edge) & (x0 > 0)) | ((b[:, 1] <= y0 + edge) & (y0 > 0)) | ((b[:, 2] >= x1 - edge) & (x1 < W)) | ((b[:, 3] >= y1 - edge) & (y1 < H))
                b, s, c = b[~cut], s[~cut], c[~cut]
            parts.append((b, s, c))
    b = np.concatenate([p[0].reshape(-1, 4) for p in parts])
    s = np.concatenate([p[1].reshape(-1) for p in parts])
    c = np.concatenate([p[2].reshape(-1) for p in parts])
    if mode != "full":
        b, s, c = _nms(b, s, c, nms_iou)
    return b, s, c


def run(
    gt_path,
    images_dir,
    out_path,
    weights,
    backend="ultralytics",
    mode="full",
    imgsz=640,
    tile=640,
    overlap=0.2,
    conf=0.01,
    classes_json=None,
    name_map=None,
    device=None,
    rfdetr_variant="base",
    limit=None,
):
    """classes_json: written by sobench export (model index -> dataset category id).
    name_map: {'model class name': 'dataset class name'} for off-the-shelf models,
              e.g. {'person': 'swimmer', 'boat': 'boat'}; other classes are dropped."""
    gt = coco.load(gt_path)
    classes = json.load(open(classes_json)) if classes_json else None
    if backend == "ultralytics":
        be = UltralyticsBackend(weights, imgsz, device)
    elif backend == "rfdetr":
        be = RFDETRBackend(weights, rfdetr_variant, imgsz if imgsz != 640 else None, classes)
    else:
        raise ValueError(backend)

    name_to_cat = {c["name"]: c["id"] for c in gt["categories"]}
    if classes:
        idx_to_cat = {c["index"]: c["id"] for c in classes}
    elif name_map:
        idx_to_cat = {i: name_to_cat[name_map[n]] for i, n in be.names.items() if n in name_map}
    else:
        idx_to_cat = {i: name_to_cat[n] for i, n in be.names.items() if n in name_to_cat}
    if not idx_to_cat:
        raise SystemExit("no model class maps to a dataset category; pass --classes or --name-map")

    images = gt["images"][:limit] if limit else gt["images"]
    dets, times = [], []
    for k, im in enumerate(images):
        img = Image.open(Path(images_dir) / im["file_name"]).convert("RGB")
        t0 = time.perf_counter()
        b, s, c = infer_image(be, img, mode, tile, overlap, conf)
        dt = time.perf_counter() - t0
        if k > 0:  # skip warm-up
            times.append(dt)
        for bb, ss, cc in zip(b, s, c):
            if int(cc) not in idx_to_cat:
                continue
            x0, y0, x1, y1 = [float(v) for v in bb]
            dets.append({"image_id": im["id"], "category_id": idx_to_cat[int(cc)], "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)], "score": round(float(ss), 5)})
        if (k + 1) % 100 == 0:
            print(f"[predict] {k + 1}/{len(images)}  {1000 * np.mean(times):.0f} ms/img")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dets))
    dev = device or "auto"
    try:
        import torch

        if torch.cuda.is_available() and dev != "cpu":
            dev = torch.cuda.get_device_name(0)
        else:
            dev = f"CPU ({platform.processor() or platform.machine()})"
    except Exception:
        pass
    timing = {"ms_per_image": 1000 * float(np.mean(times)) if times else float("nan"), "device": dev, "mode": mode, "imgsz": imgsz, "tile": tile if mode != "full" else None, "n_images": len(images)}
    out_path.with_suffix(".timing.json").write_text(json.dumps(timing, indent=2))
    print(f"[predict] wrote {len(dets)} detections -> {out_path}  ({timing['ms_per_image']:.0f} ms/img on {dev})")
    return out_path
