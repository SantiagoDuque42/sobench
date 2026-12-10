"""Fine-tune RF-DETR on a folder written by `sobench export --format coco`.

python scripts/train_rfdetr.py DATA_DIR OUT_DIR --variant medium --epochs 40 --batch 8 --resolution 640
The best checkpoint lands in OUT_DIR/checkpoint_best_total.pth; pass it to
`sobench predict --backend rfdetr --weights ... --rfdetr-variant medium --classes DATA_DIR/classes.json`.
"""
import argparse

import rfdetr

VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "base": "RFDETRBase", "medium": "RFDETRMedium", "large": "RFDETRLarge"}

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("out")
p.add_argument("--variant", default="medium", choices=VARIANTS)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--grad-accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--resolution", type=int, default=None, help="must be divisible by the patch block size (e.g. 576, 640, 704)")
p.add_argument("--wandb", action="store_true")
a = p.parse_args()

model = getattr(rfdetr, VARIANTS[a.variant])()
kw = dict(dataset_dir=a.data, output_dir=a.out, epochs=a.epochs, batch_size=a.batch, grad_accum_steps=a.grad_accum, lr=a.lr)
if a.resolution:
    kw["resolution"] = a.resolution
if a.wandb:
    kw["wandb"] = True
model.train(**kw)
