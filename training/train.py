"""
Fine-tune YOLO11n (COCO-pretrained) to detect emergency vehicles:
ambulance, fire_truck, police.

    python training/build_dataset.py   # once, after download_data.py
    python training/train.py           # writes training/runs/emergency/weights/best.pt

Defaults fit a 6 GB laptop GPU (RTX 4050). Pass --device cpu to train without a GPU (slow).
"""
import argparse
import os

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "training", "data", "merged", "data.yaml")
RUNS = os.path.join(ROOT, "training", "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=DATA,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=20,        # stop early if val mAP stops improving
        seed=42,
        deterministic=True,
        project=RUNS,
        name="emergency",
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
