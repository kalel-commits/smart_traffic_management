"""
Download the emergency-vehicle datasets from Roboflow Universe (all CC BY 4.0)
in YOLO format, into training/data/raw/<name>/.

Needs ROBOFLOW_API_KEY in the project-root .env (free Roboflow account).
Uses Roboflow's REST API directly instead of the `roboflow` pip package, which
pins its own opencv/numpy versions.

    python training/download_data.py
"""
import io
import os
import sys
import time
import zipfile

import requests
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "training", "data", "raw")

# name -> (workspace, project, version)
SOURCES = {
    "shikha": ("shikha-eavtx", "emergency_vehicle", 2),
    "bahrain": ("university-of-bahrain-jo5ea", "emergency-vehicles-det", 6),
    "christ": ("christ-university-bangalore", "ambulance-detection-jzo5g", 2),
    "abbyy": ("yolo-abbyy", "emergencyvehicledetectionnew", 1),
}
EXPORT_FORMAT = "yolov11"


def export_link(api_key, workspace, project, version):
    url = f"https://api.roboflow.com/{workspace}/{project}/{version}/{EXPORT_FORMAT}"
    for _ in range(60):  # Roboflow may need to generate the export first
        resp = requests.get(url, params={"api_key": api_key}, timeout=60)
        resp.raise_for_status()
        link = resp.json().get("export", {}).get("link")
        if link:
            return link
        time.sleep(5)
    raise TimeoutError(f"export for {workspace}/{project}/{version} was not ready")


def main():
    load_dotenv(os.path.join(ROOT, ".env"))
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        sys.exit("ROBOFLOW_API_KEY is not set in .env")

    for name, (workspace, project, version) in SOURCES.items():
        target = os.path.join(RAW_DIR, name)
        if os.path.isdir(target) and os.listdir(target):
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: requesting export of {workspace}/{project} v{version}")
        link = export_link(api_key, workspace, project, version)
        data = requests.get(link, timeout=600).content
        os.makedirs(target, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(target)
        print(f"{name}: {len(data) / 1e6:.1f} MB extracted to {target}")


if __name__ == "__main__":
    main()
