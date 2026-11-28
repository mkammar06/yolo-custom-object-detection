"""Run the trained detector on an image (or folder / video) and save the annotated result.

Usage:
    python predict.py --source path/to/image.jpg
    python predict.py --source dataset/images/val --conf 0.25
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

# Absolute path on purpose: Ultralytics 8.4 nests a relative project under runs/<task>/.
RUNS = Path(__file__).resolve().parent / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image, folder, video or URL")
    ap.add_argument("--weights", default=str(RUNS / "dog_fish" / "weights" / "best.pt"))
    ap.add_argument("--conf", default=0.25, type=float, help="minimum confidence to keep a box")
    ap.add_argument("--imgsz", default=640, type=int)
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(args.source, conf=args.conf, imgsz=args.imgsz, save=True, project=str(RUNS), name="predict", exist_ok=True)

    for r in results:
        print(f"\n{r.path}: {len(r.boxes)} object(s)")
        for box in r.boxes:
            name = model.names[int(box.cls[0])]
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
            print(f"  {name:<6} conf={float(box.conf[0]):.2f}  box=({x1}, {y1}, {x2}, {y2})")
    print(f"\nAnnotated images saved to: {results[0].save_dir}")


if __name__ == "__main__":
    main()
