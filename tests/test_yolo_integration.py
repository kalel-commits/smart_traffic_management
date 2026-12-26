"""
Real-model integration test: loads the actual yolo11n.pt weights (no mocking) and
runs inference on a real photograph, then feeds the REAL ultralytics Results object
through vehicle_detection.extract_detections to prove the two actually interoperate
(the unit tests in test_vehicle_detection.py use a hand-built fake Results object;
this test validates that fake matches the real library's shape).

Also asserts, directly against the loaded model, that no ambulance/police/fire-truck
class exists -- this is the evidence behind why emergency_detector.py exists as a
separate heuristic rather than a YOLO class lookup.
"""
import os

import cv2
import pytest

import vehicle_detection as vd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "yolo11n.pt")

try:
    from ultralytics import YOLO
    import ultralytics
    SAMPLE_IMAGE = os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")
except ImportError:  # pragma: no cover
    YOLO = None
    SAMPLE_IMAGE = None

pytestmark = pytest.mark.skipif(
    YOLO is None or not os.path.exists(MODEL_PATH) or not os.path.exists(SAMPLE_IMAGE or ""),
    reason="Requires yolo11n.pt weights and the ultralytics sample image on disk",
)


@pytest.fixture(scope="module")
def real_model():
    return YOLO(MODEL_PATH)


class TestRealModelClasses:
    def test_no_emergency_vehicle_class_exists(self, real_model):
        """Confirms, against the real weights, that no COCO class the model can
        output represents an ambulance/police car/fire truck -- the reason
        emergency_detector.py exists as a separate pixel-based classifier."""
        names = {v.lower() for v in real_model.names.values()}
        for forbidden in ("ambulance", "police", "police car", "fire truck", "cops"):
            assert forbidden not in names

    def test_expected_vehicle_classes_exist(self, real_model):
        names = {v.lower() for v in real_model.names.values()}
        assert {"car", "bus", "truck", "motorcycle", "bicycle"}.issubset(names)


class TestRealInferencePipeline:
    def test_detects_a_bus_in_the_sample_photo(self, real_model):
        frame = cv2.imread(SAMPLE_IMAGE)
        assert frame is not None

        original_height, original_width = frame.shape[:2]
        new_width, new_height = vd.resize_dims_for_inference(original_width, original_height)
        infer_frame = cv2.resize(frame, (new_width, new_height)) if (new_width, new_height) != (original_width, original_height) else frame

        results = real_model(infer_frame, verbose=False, conf=vd.DEFAULT_CONF_THRESHOLD,
                              iou=vd.DEFAULT_IOU_THRESHOLD, imgsz=vd.DEFAULT_IMG_SIZE)

        detections = vd.extract_detections(
            results, frame_shape=(original_height, original_width), new_size=(new_width, new_height)
        )

        classes_found = {d["class"] for d in detections}
        assert "bus" in classes_found, f"expected a bus detection, got: {detections}"

        for d in detections:
            x1, y1, x2, y2 = d["box_px"]
            assert 0 <= x1 < x2 <= original_width
            assert 0 <= y1 < y2 <= original_height
            assert d["confidence"] >= vd.DEFAULT_CONF_THRESHOLD

    def test_emergency_annotation_runs_on_real_detections_without_error(self, real_model):
        frame = cv2.imread(SAMPLE_IMAGE)
        results = real_model(frame, verbose=False, conf=vd.DEFAULT_CONF_THRESHOLD, iou=vd.DEFAULT_IOU_THRESHOLD)
        detections = vd.extract_detections(results, frame_shape=frame.shape[:2], new_size=frame.shape[:2][::-1])
        has_emergency = vd.annotate_emergency(frame, detections)
        assert isinstance(has_emergency, bool)
        for d in detections:
            assert "emergency" in d and isinstance(d["emergency"], bool)
