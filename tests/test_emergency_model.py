"""
Real-model tests for the fine-tuned emergency detector (models/emergency_yolo11n.pt).

- Class names must match what vehicle_detection.extract_emergency_boxes expects.
- An ordinary city bus (ultralytics' bundled bus.jpg) must NOT be flagged: this is
  the exact failure mode the hard-negative retraining fixed.
- Held-out test-split ambulances must be detected. The dataset is not committed
  (see training/README section in the main README), so that test skips when the
  local test split is absent.
"""
import glob
import os

import cv2
import pytest

import vehicle_detection as vd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "emergency_yolo11n.pt")
TEST_SPLIT = os.path.join(ROOT, "training", "data", "merged", "test")

try:
    from ultralytics import YOLO
    import ultralytics
    BUS_IMAGE = os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")
except ImportError:  # pragma: no cover
    YOLO = None
    BUS_IMAGE = None

pytestmark = pytest.mark.skipif(
    YOLO is None or not os.path.exists(MODEL_PATH),
    reason="ultralytics or models/emergency_yolo11n.pt not available",
)


@pytest.fixture(scope="module")
def model():
    return YOLO(MODEL_PATH)


def _emergency_boxes(model, image):
    h, w = image.shape[:2]
    results = model(image, verbose=False, conf=vd.EMERGENCY_CONF_THRESHOLD,
                    imgsz=vd.EMERGENCY_IMG_SIZE)
    return vd.extract_emergency_boxes(results, frame_shape=(h, w), new_size=(w, h))


def test_class_names_match_pipeline(model):
    assert tuple(model.names[i] for i in sorted(model.names)) == vd.EMERGENCY_CLASS_NAMES


def test_ordinary_bus_is_not_an_emergency(model):
    image = cv2.imread(BUS_IMAGE)
    assert image is not None
    assert _emergency_boxes(model, image) == []


def _held_out_ambulances(limit=5):
    """Real-photo test images containing exactly one ambulance label."""
    found = []
    for label in sorted(glob.glob(os.path.join(TEST_SPLIT, "labels", "christ__*.txt"))):
        with open(label) as f:
            rows = [line.split() for line in f.read().splitlines() if line.strip()]
        if len(rows) == 1 and rows[0][0] == "0":
            image = os.path.join(TEST_SPLIT, "images", os.path.basename(label)[:-4] + ".jpg")
            if os.path.exists(image):
                found.append(image)
        if len(found) >= limit:
            break
    return found


@pytest.mark.skipif(not _held_out_ambulances(), reason="local test split not built")
def test_detects_held_out_ambulances(model):
    images = _held_out_ambulances()
    hits = 0
    for path in images:
        boxes = _emergency_boxes(model, cv2.imread(path))
        if any(b["class"] == "ambulance" for b in boxes):
            hits += 1
    assert hits >= len(images) - 1, f"only {hits}/{len(images)} ambulances detected"
