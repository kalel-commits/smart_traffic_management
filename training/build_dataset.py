"""
Merge the downloaded Roboflow datasets into one YOLO detection dataset with
three classes, at training/data/merged/.

    0 ambulance   1 fire_truck   2 police

What it does:
- remaps each source's class names onto the three classes above;
- converts polygon labels (Roboflow exports some as polygons) to boxes;
- keeps images whose only labels are "Not Ambulance" as negatives (no boxes);
- drops images containing a "vip" label: a VIP car with a beacon should not be
  taught as background;
- adds "hard negatives" (COCO train2017 photos of buses, trucks, cars and
  motorbikes, from download_negatives.py) with no labels, split 80/10/10, so the
  model learns that an ordinary bus or red truck is not an emergency vehicle;
- Shikha has no test split, so its validation split is halved into val/test;
- removes near-duplicate images (difference hash, Hamming distance <= 4) from
  train when they also appear in val or test, and from val when they appear in
  test, so the test score is not inflated by leaked images.

    python training/build_dataset.py
"""
import collections
import hashlib
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "training", "data", "raw")
OUT_DIR = os.path.join(ROOT, "training", "data", "merged")
NEG_DIR = os.path.join(ROOT, "training", "data", "negatives", "images")

CLASSES = ["ambulance", "fire_truck", "police"]
DROP = "drop"            # remove this label, keep the image
DROP_IMAGE = "drop_img"  # remove the whole image

# source -> {source class id: target class id | DROP | DROP_IMAGE}
CLASS_MAPS = {
    "shikha": {0: 0, 1: 1, 2: 2},                 # Ambulance, Fire-Truck, Police-car
    "bahrain": {0: 0, 1: 0, 2: 1, 3: 1},          # ambulance_off/on, firetruck_off/on
    "christ": {0: 0, 1: DROP},                     # Ambulance2, Not Ambulance2
    "abbyy": {0: 0, 1: 1, 2: 2, 3: DROP_IMAGE},    # ambulance, fireengine, police, vip
}
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}
DUP_HAMMING = 4
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_label_line(line):
    """Return (class_id, (xc, yc, w, h)) for a YOLO box or polygon line, or None."""
    parts = line.split()
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        xc, yc, w, h = vals
    elif len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return None
    if w <= 0.002 or h <= 0.002:
        return None
    return cls, (xc, yc, w, h)


def dhash(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_matrix(a, b):
    """Pairwise Hamming distances between two arrays of 64-bit hashes."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    count = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(64):
        count += ((x >> np.uint64(shift)) & np.uint64(1)).astype(np.uint8)
    return count


def collect():
    items = []  # dicts: source, split, image, labels
    stats = collections.Counter()
    for source, cmap in CLASS_MAPS.items():
        for raw_split, split in SPLIT_MAP.items():
            img_dir = os.path.join(RAW_DIR, source, raw_split, "images")
            lbl_dir = os.path.join(RAW_DIR, source, raw_split, "labels")
            if not os.path.isdir(img_dir):
                continue
            for name in sorted(os.listdir(img_dir)):
                if not name.lower().endswith(IMG_EXTS):
                    continue
                stem = os.path.splitext(name)[0]
                lbl_path = os.path.join(lbl_dir, stem + ".txt")
                lines = open(lbl_path, encoding="utf-8").read().splitlines() if os.path.exists(lbl_path) else []
                labels, drop_image = [], False
                for line in lines:
                    parsed = parse_label_line(line)
                    if parsed is None:
                        continue
                    target = cmap.get(parsed[0], DROP)
                    if target == DROP_IMAGE:
                        drop_image = True
                        break
                    if target == DROP:
                        continue
                    labels.append((target, parsed[1]))
                if drop_image:
                    stats["dropped_vip_images"] += 1
                    continue
                final_split = split
                if source == "shikha" and raw_split == "valid":
                    # deterministic half/half split of Shikha's valid set into val/test
                    h = int(hashlib.md5(stem.split(".rf.")[0].encode()).hexdigest(), 16)
                    final_split = "test" if h % 2 else "val"
                items.append({"source": source, "split": final_split,
                              "image": os.path.join(img_dir, name), "labels": labels})

    if os.path.isdir(NEG_DIR):
        for name in sorted(os.listdir(NEG_DIR)):
            if not name.lower().endswith(IMG_EXTS):
                continue
            bucket = int(hashlib.md5(name.encode()).hexdigest(), 16) % 10
            split = "test" if bucket == 0 else "val" if bucket == 1 else "train"
            items.append({"source": "coco_neg", "split": split,
                          "image": os.path.join(NEG_DIR, name), "labels": []})
    else:
        print(f"note: {NEG_DIR} not found, building without hard negatives")
    return items, stats


def remove_leaks(items, stats):
    for it in items:
        it["hash"] = dhash(it["image"])
    items = [it for it in items if it["hash"] is not None]

    # Higher-priority split wins: anything duplicated into test is removed from val/train.
    for keep_split, drop_split in (("test", "val"), ("test", "train"), ("val", "train")):
        keep = np.array([it["hash"] for it in items if it["split"] == keep_split], dtype=np.uint64)
        cand_idx = [i for i, it in enumerate(items) if it["split"] == drop_split]
        if len(keep) == 0 or not cand_idx:
            continue
        cand = np.array([items[i]["hash"] for i in cand_idx], dtype=np.uint64)
        leaked = set()
        for start in range(0, len(cand), 512):
            d = hamming_matrix(cand[start:start + 512], keep)
            for j in np.where(d.min(axis=1) <= DUP_HAMMING)[0]:
                leaked.add(cand_idx[start + j])
        stats[f"removed_{drop_split}_dups_of_{keep_split}"] += len(leaked)
        items = [it for i, it in enumerate(items) if i not in leaked]
    return items


def write(items):
    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(OUT_DIR, split, "images"))
        os.makedirs(os.path.join(OUT_DIR, split, "labels"))
    for it in items:
        base = f"{it['source']}__{os.path.splitext(os.path.basename(it['image']))[0]}"
        ext = os.path.splitext(it["image"])[1]
        shutil.copy2(it["image"], os.path.join(OUT_DIR, it["split"], "images", base + ext))
        with open(os.path.join(OUT_DIR, it["split"], "labels", base + ".txt"), "w", encoding="utf-8") as f:
            for cls, (xc, yc, w, h) in it["labels"]:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    with open(os.path.join(OUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {OUT_DIR.replace(os.sep, '/')}\n")
        f.write("train: train/images\nval: val/images\ntest: test/images\n")
        f.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))


def report(items, stats):
    print("Dropped / removed:", dict(stats))
    for split in ("train", "val", "test"):
        part = [it for it in items if it["split"] == split]
        boxes = collections.Counter(CLASSES[c] for it in part for c, _ in it["labels"])
        negatives = sum(1 for it in part if not it["labels"])
        sources = collections.Counter(it["source"] for it in part)
        print(f"{split:5s} images={len(part):5d} negatives={negatives:4d} boxes={dict(boxes)} sources={dict(sources)}")


def main():
    items, stats = collect()
    items = remove_leaks(items, stats)
    write(items)
    report(items, stats)
    print("Wrote", os.path.join(OUT_DIR, "data.yaml"))


if __name__ == "__main__":
    main()
