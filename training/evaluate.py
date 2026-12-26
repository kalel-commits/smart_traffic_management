"""
Evaluate the fine-tuned emergency-vehicle model and compare it with the HSV
light-bar heuristic it replaces. Writes training/results/metrics.json.

    python training/evaluate.py [--weights path/to/best.pt] [--coco-dir training/data/coco/val2017]

1. Box-level metrics on the held-out test split (mAP50, mAP50-95, per-class P/R).
2. Confidence-threshold sweep on the val split (image level), to pick the app threshold.
3. Image-level comparison on the test split: "does this image contain an emergency
   vehicle?" for the trained model vs. the HSV pipeline exactly as the app ran it
   (COCO YOLO11n vehicles -> HSV check on each crop).
4. False alarms on everyday traffic: COCO val2017 images in which YOLO11n finds at
   least one vehicle. Images whose captions mention an ambulance, fire truck, police,
   etc. are skipped, so every flagged image left is a false alarm. Flagged images are
   saved to training/results/coco_flagged/ for manual review.
5. Inference speed (ms per frame) on CPU and, if present, GPU.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import vehicle_detection as vd  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "training"))
from download_negatives import emergency_image_ids  # noqa: E402

DATA = os.path.join(ROOT, "training", "data", "merged", "data.yaml")
MERGED = os.path.join(ROOT, "training", "data", "merged")
RESULTS = os.path.join(ROOT, "training", "results")
IMG_EXTS = (".jpg", ".jpeg", ".png")


def list_images(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(IMG_EXTS))


def has_label(image_path):
    lbl = image_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    lbl = os.path.splitext(lbl)[0] + ".txt"
    return os.path.exists(lbl) and any(line.strip() for line in open(lbl, encoding="utf-8"))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def max_emergency_conf(model, img, device):
    """Highest emergency-box confidence in the image (0 if none)."""
    res = model(img, imgsz=vd.EMERGENCY_IMG_SIZE, conf=0.05, verbose=False, device=device)
    confs = [float(c) for r in res if r.boxes is not None for c in r.boxes.conf]
    return max(confs) if confs else 0.0


def vehicles(coco_model, frame, device):
    """The app's vehicle-detection step: resize like the app, run COCO YOLO11n."""
    h, w = frame.shape[:2]
    nw, nh = vd.resize_dims_for_inference(w, h)
    infer = cv2.resize(frame, (nw, nh)) if (nw, nh) != (w, h) else frame
    res = coco_model(infer, verbose=False, conf=vd.DEFAULT_CONF_THRESHOLD, iou=vd.DEFAULT_IOU_THRESHOLD,
                     imgsz=vd.DEFAULT_IMG_SIZE, device=device)
    return vd.extract_detections(res, frame_shape=(h, w), new_size=(nw, nh))


def hsv_flag(coco_model, frame, device):
    """The old pipeline: COCO vehicles, then the HSV light-bar check on each crop."""
    dets = vehicles(coco_model, frame, device)
    return vd.annotate_emergency(frame, dets) if dets else False


def box_metrics(weights, device):
    m = YOLO(weights).val(data=DATA, split="test", imgsz=vd.EMERGENCY_IMG_SIZE, device=device,
                          plots=False, verbose=False, project=os.path.join(ROOT, "training", "runs"),
                          name="test_eval", exist_ok=True)
    names = m.names
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[names[int(c)]] = {
            "precision": round(float(m.box.p[i]), 4),
            "recall": round(float(m.box.r[i]), 4),
            "mAP50": round(float(m.box.ap50[i]), 4),
            "mAP50_95": round(float(m.box.ap[i]), 4),
        }
    return {
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "per_class": per_class,
    }


def threshold_sweep(model, device):
    imgs = list_images(os.path.join(MERGED, "val", "images"))
    scored = [(max_emergency_conf(model, cv2.imread(p), device), has_label(p)) for p in imgs]
    sweep = []
    for t in (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        tp = sum(1 for s, y in scored if y and s >= t)
        fp = sum(1 for s, y in scored if not y and s >= t)
        fn = sum(1 for s, y in scored if y and s < t)
        p, r, f1 = prf(tp, fp, fn)
        sweep.append({"threshold": t, "precision": p, "recall": r, "f1": f1})
    return sweep


def image_level_test(model, coco_model, threshold, device):
    imgs = list_images(os.path.join(MERGED, "test", "images"))
    counts = {"trained": [0, 0, 0, 0], "hsv": [0, 0, 0, 0]}  # tp, fp, fn, tn
    for p in imgs:
        frame = cv2.imread(p)
        y = has_label(p)
        preds = {
            "trained": max_emergency_conf(model, frame, device) >= threshold,
            "hsv": hsv_flag(coco_model, frame, device),
        }
        for k, pred in preds.items():
            idx = 0 if (pred and y) else 1 if (pred and not y) else 2 if (y and not pred) else 3
            counts[k][idx] += 1
    out = {"images": len(imgs), "positives": sum(1 for p in imgs if has_label(p))}
    for k, (tp, fp, fn, tn) in counts.items():
        p, r, f1 = prf(tp, fp, fn)
        out[k] = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    return out


def coco_false_alarms(model, coco_model, coco_dir, threshold, device):
    flagged_dir = os.path.join(RESULTS, "coco_flagged")
    os.makedirs(flagged_dir, exist_ok=True)
    captions = os.path.join(os.path.dirname(coco_dir), "annotations", "captions_val2017.json")
    skip = emergency_image_ids(captions) if os.path.exists(captions) else set()
    n_vehicle_imgs, n_skipped, flagged = 0, 0, {"trained": [], "hsv": []}
    for p in list_images(coco_dir):
        if int(os.path.splitext(os.path.basename(p))[0]) in skip:
            n_skipped += 1
            continue
        frame = cv2.imread(p)
        dets = vehicles(coco_model, frame, device)
        if not dets:
            continue
        n_vehicle_imgs += 1
        if max_emergency_conf(model, frame, device) >= threshold:
            flagged["trained"].append(os.path.basename(p))
            res = model(frame, imgsz=vd.EMERGENCY_IMG_SIZE, conf=threshold, verbose=False, device=device)
            cv2.imwrite(os.path.join(flagged_dir, "trained_" + os.path.basename(p)), res[0].plot())
        if vd.annotate_emergency(frame, dets):
            flagged["hsv"].append(os.path.basename(p))
    return {
        "vehicle_images": n_vehicle_imgs,
        "skipped_emergency_caption_images": n_skipped,
        "trained_flagged": len(flagged["trained"]),
        "hsv_flagged": len(flagged["hsv"]),
        "trained_false_alarm_rate": round(len(flagged["trained"]) / max(1, n_vehicle_imgs), 4),
        "hsv_false_alarm_rate": round(len(flagged["hsv"]) / max(1, n_vehicle_imgs), 4),
        "trained_flagged_files": flagged["trained"],
    }


def speed(weights, n=50):
    imgs = [cv2.imread(p) for p in list_images(os.path.join(MERGED, "test", "images"))[:n]]
    devices = ["cpu"] + (["0"] if torch.cuda.is_available() else [])
    out = {}
    for device in devices:
        for label, path, size in (("vehicle_yolo11n", "yolo11n.pt", vd.DEFAULT_IMG_SIZE),
                                  ("emergency_model", weights, vd.EMERGENCY_IMG_SIZE)):
            m = YOLO(path)
            for img in imgs[:5]:  # warm-up
                m(img, imgsz=size, verbose=False, device=device)
            start = time.perf_counter()
            for img in imgs:
                m(img, imgsz=size, verbose=False, device=device)
            ms = (time.perf_counter() - start) / len(imgs) * 1000
            out[f"{label}_{'gpu' if device != 'cpu' else 'cpu'}_ms"] = round(ms, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "training", "runs", "emergency", "weights", "best.pt"))
    ap.add_argument("--coco-dir", default=os.path.join(ROOT, "training", "data", "coco", "val2017"))
    ap.add_argument("--threshold", type=float, default=vd.EMERGENCY_CONF_THRESHOLD)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    model, coco_model = YOLO(args.weights), YOLO("yolo11n.pt")
    results = {"weights": os.path.relpath(args.weights, ROOT), "threshold": args.threshold}

    print("1/5 box metrics on test split ...")
    results["test_box_metrics"] = box_metrics(args.weights, args.device)
    print("2/5 threshold sweep on val split ...")
    results["val_threshold_sweep"] = threshold_sweep(model, args.device)
    print("3/5 image-level comparison on test split ...")
    results["test_image_level"] = image_level_test(model, coco_model, args.threshold, args.device)
    if os.path.isdir(args.coco_dir):
        print("4/5 false alarms on COCO val2017 vehicle images ...")
        results["coco_false_alarms"] = coco_false_alarms(model, coco_model, args.coco_dir, args.threshold, args.device)
    else:
        print(f"4/5 skipped: {args.coco_dir} not found")
    print("5/5 speed ...")
    results["speed"] = speed(args.weights)

    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    summary = {k: v for k, v in results.items() if k != "coco_false_alarms"}
    if "coco_false_alarms" in results:
        summary["coco_false_alarms"] = {k: v for k, v in results["coco_false_alarms"].items()
                                        if k != "trained_flagged_files"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
