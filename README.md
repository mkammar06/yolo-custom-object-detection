# Custom Object Detection with YOLOv8 + Label Studio

Train a YOLOv8 detector on your own labelled images, end to end:

```
Label Studio  ──export (YOLO)──▶  prepare_dataset.py  ──▶  train.py  ──▶  predict.py
 draw boxes                        train/val split          fine-tune      boxes on new
                                   + data.yaml              yolov8n.pt     images
```

This repo detects two classes, **Dog** and **Fish**, and was built as a hands-on exercise for an M.Tech Computer Vision course (object detection / transfer learning).

![Predictions on validation images](assets/predictions.jpg)

## Results

Fine-tuned from COCO-pretrained `yolov8n.pt` for 30 epochs at 640 px on an Apple M4 GPU (`mps`), about 45 seconds.

| Class | Val images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Dog  | 1 | 0.88 | 1.00 | 1.00 | 0.60 |
| Fish | 2 | 0.10 | 0.50 | 0.31 | 0.18 |
| **All** | 3 | 0.49 | 0.75 | **0.65** | **0.39** |

> **Read these numbers as a pipeline check, not model quality.** The dataset has only 6 images (4 unique photos), so
> validation is 3 images. On the koi photo the model draws several overlapping Fish boxes, the usual sign of too little
> training data. Label 50–100 images per class for a model you can trust.

<details>
<summary>Training curves and confusion matrix</summary>

![Training curves](assets/training_curves.png)
![Confusion matrix](assets/confusion_matrix.png)
</details>

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py                    # fine-tune on dataset/ -> runs/dog_fish/weights/best.pt
python predict.py --source dataset/images/val
```

`train.py` picks CUDA, Apple `mps` or CPU automatically. Useful flags: `--epochs`, `--imgsz`, `--batch`, `--model`.
Annotated predictions are saved to `runs/predict/`.

Prefer a notebook? Open [`yolo_custom_training.ipynb`](yolo_custom_training.ipynb). It runs the same steps and also draws a
ground-truth box from a label file so you can see the YOLO format.

## Label your own images

1. **Install and start Label Studio** (kept outside the project venv, since it pins its own Django/numpy):
   ```bash
   uv tool install --python 3.12 --with 'sentry-sdk>=2.16,<3' label-studio
   label-studio start             # opens http://localhost:8080
   ```
   The `sentry-sdk<3` pin matters: Label Studio 1.23 crashes on start with
   `TypeError: Unknown option 'send_default_pii'` if sentry-sdk 3.x is installed.
2. **Create a project** with the *Object Detection with Bounding Boxes* template, set your class names, import images, and draw boxes.
3. **Export** with format **YOLO** and unzip it. You get `classes.txt`, `images/` and `labels/` (one `.txt` per image).
4. **Split it** into train/val and generate `data.yaml`:
   ```bash
   python prepare_dataset.py --export ~/Downloads/<your-export-folder> --val-ratio 0.2
   ```
   Identical photos (for example, the same image uploaded twice) are kept in the same split, so validation never sees a training photo.
5. **Train and predict** as in Quick start.

### YOLO label format

One line per box: `class x_center y_center width height`, all as fractions of the image width/height (0–1).

```
0 0.502 0.542 0.978 0.786      # Dog, centred, box covers 98% x 79% of the image
```

## Project structure

```
├── prepare_dataset.py        Label Studio export -> dataset/ (train/val split + data.yaml)
├── train.py                  fine-tune yolov8n.pt, then report mAP on val
├── predict.py                run best.pt on images/folders/videos, save annotated output
├── yolo_custom_training.ipynb  the same pipeline as a notebook
├── requirements.txt
├── dataset/
│   ├── data.yaml             train/val paths (relative to this file) + class names
│   ├── classes.txt
│   ├── images/{train,val}/
│   └── labels/{train,val}/
└── assets/                   images used in this README
```

`runs/` and `*.pt` weights are git-ignored; `train.py` recreates them.

## Credits

Photos from [Pexels](https://www.pexels.com/) (free to use under the Pexels license) by Neslihan Ercan, Limoo, Tiago Fagundes Soares and Phiraphon Srithakae.
Detector: [Ultralytics YOLOv8](https://docs.ultralytics.com/).
