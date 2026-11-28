"""Fine-tune a COCO-pretrained YOLOv8 model on the custom dataset.

Usage:
    python train.py                       # defaults: yolov8n.pt, 50 epochs, 640px
    python train.py --epochs 5 --imgsz 320
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

# Absolute path on purpose: Ultralytics 8.4 nests a relative project under runs/<task>/.
RUNS = Path(__file__).resolve().parent / "runs"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained weights to start from")
    ap.add_argument("--epochs", default=50, type=int)
    ap.add_argument("--imgsz", default=640, type=int)
    ap.add_argument("--batch", default=16, type=int)
    ap.add_argument("--device", default=None, help="cpu, mps or a CUDA index; auto-detected if omitted")
    ap.add_argument("--name", default="dog_fish")
    args = ap.parse_args()

    device = args.device or pick_device()
    print(f"Training on device: {device}")

    model = YOLO(args.model)  # transfer learning: start from COCO weights, not random init
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(RUNS),
        name=args.name,
        exist_ok=True,
    )

    best = YOLO(RUNS / args.name / "weights" / "best.pt")
    metrics = best.val(data=args.data, imgsz=args.imgsz, device=device, project=str(RUNS), name=f"{args.name}_val", exist_ok=True)
    print(f"\nmAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Best weights: {RUNS / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
