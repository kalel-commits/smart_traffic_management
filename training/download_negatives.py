"""
Download "hard negative" images for the emergency-vehicle model: everyday photos
of buses, trucks, cars and motorbikes from COCO train2017, with no emergency
vehicle in them. Added to the dataset with no labels, they teach the model that a
bus or a red truck is not an ambulance or a fire truck.

Images whose COCO captions mention an ambulance, fire truck, police, etc. are
skipped, so real emergency vehicles don't end up labelled as background.

COCO val2017 is NOT used here: it stays held out for the false-alarm test in
evaluate.py.

Needs training/data/coco/annotations/{instances,captions}_train2017.json from
http://images.cocodataset.org/annotations/annotations_trainval2017.zip

    python training/download_negatives.py [--per-group 1100]
"""
import argparse
import collections
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN_DIR = os.path.join(ROOT, "training", "data", "coco", "annotations")
OUT_DIR = os.path.join(ROOT, "training", "data", "negatives", "images")

CAR, MOTORCYCLE, BUS, TRUCK = 3, 4, 6, 8  # COCO category ids
GROUPS = {"bus": {BUS}, "truck": {TRUCK}, "car_moto": {CAR, MOTORCYCLE}}
MIN_AREA_FRACTION = 0.015  # the vehicle must be reasonably visible

EMERGENCY_WORDS = re.compile(
    r"\b(ambulances?|fire ?trucks?|fire ?engines?|firetrucks?|fire ?fighters?|firemen|fireman|"
    r"police|policem[ae]n|cops?|sheriffs?|patrol|squad car|emergency|paramedics?|rescue|siren)\b",
    re.IGNORECASE,
)


def emergency_image_ids(captions_path):
    caps = json.load(open(captions_path, encoding="utf-8"))
    return {c["image_id"] for c in caps["annotations"] if EMERGENCY_WORDS.search(c["caption"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=1100)
    args = ap.parse_args()

    inst = json.load(open(os.path.join(ANN_DIR, "instances_train2017.json"), encoding="utf-8"))
    excluded = emergency_image_ids(os.path.join(ANN_DIR, "captions_train2017.json"))
    images = {im["id"]: im for im in inst["images"]}

    # image id -> set of vehicle categories that are large enough to matter
    big = collections.defaultdict(set)
    for a in inst["annotations"]:
        if a["category_id"] in (CAR, MOTORCYCLE, BUS, TRUCK) and not a.get("iscrowd"):
            im = images[a["image_id"]]
            if a["area"] >= MIN_AREA_FRACTION * im["width"] * im["height"]:
                big[a["image_id"]].add(a["category_id"])

    rng = random.Random(42)
    chosen = set()
    for group, cats in GROUPS.items():
        pool = sorted(i for i, c in big.items() if c & cats and i not in excluded and i not in chosen)
        pick = rng.sample(pool, min(args.per_group, len(pool)))
        chosen.update(pick)
        print(f"{group}: {len(pool)} candidates, picked {len(pick)}")
    print(f"skipped {len(excluded)} train images whose captions mention emergency vehicles")

    os.makedirs(OUT_DIR, exist_ok=True)
    session = requests.Session()

    def fetch(image_id):
        name = images[image_id]["file_name"]
        path = os.path.join(OUT_DIR, name)
        if os.path.exists(path):
            return True
        resp = session.get(images[image_id]["coco_url"], timeout=60)
        if resp.status_code != 200:
            return False
        with open(path, "wb") as f:
            f.write(resp.content)
        return True

    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = sum(pool.map(fetch, sorted(chosen)))
    print(f"downloaded {ok}/{len(chosen)} images to {OUT_DIR}")


if __name__ == "__main__":
    main()
