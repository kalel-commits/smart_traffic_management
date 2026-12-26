"""
Tests for backend/vehicle_detection.py: vehicle-class filtering, resize math,
temporal smoothing, and turning raw (fake) YOLO results into detection dicts,
including the emergency annotation pass.
"""
import numpy as np
import pytest

import vehicle_detection as vd


class FakeBox:
    """Mimics the small slice of an ultralytics Boxes object this codebase reads."""
    def __init__(self, cls_id, conf, xyxy_box):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [xyxy_box]


class FakeResult:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class TestIsVehicleClass:
    @pytest.mark.parametrize("cls_id,name", [
        (2, "car"), (3, "motorcycle"), (5, "bus"), (7, "truck"), (1, "bicycle"),
    ])
    def test_recognizes_coco_vehicle_classes(self, cls_id, name):
        assert vd.is_vehicle_class(cls_id, name) is True

    @pytest.mark.parametrize("cls_id,name", [
        (0, "person"), (9, "traffic light"), (16, "dog"),
    ])
    def test_rejects_non_vehicle_classes(self, cls_id, name):
        assert vd.is_vehicle_class(cls_id, name) is False

    def test_ambulance_class_name_alone_is_not_magically_detected(self):
        # yolo11n.pt has no such class, but if a class dict ever contained one
        # by id it wouldn't already be in the vehicle set -- this documents that
        # emergency detection deliberately does NOT happen here.
        assert vd.is_vehicle_class(999, "ambulance") is False


class TestResizeDims:
    def test_no_resize_when_under_max(self):
        assert vd.resize_dims_for_inference(400, 300, max_size=832) == (400, 300)

    def test_downscales_large_frame_preserving_aspect_and_multiple_of_32(self):
        w, h = vd.resize_dims_for_inference(1920, 1080, max_size=832)
        assert w <= 832 and h <= 832
        assert w % 32 == 0 and h % 32 == 0
        # Rounding both dimensions independently to the nearest multiple of 32
        # introduces some aspect-ratio drift by construction; just check it's sane.
        assert abs((w / h) - (1920 / 1080)) < 0.15


class TestSmoothCount:
    def test_averages_recent_counts(self):
        history = []
        avg, history = vd.smooth_count(history, 10, history_size=3)
        assert avg == 10
        avg, history = vd.smooth_count(history, 20, history_size=3)
        assert avg == 15
        avg, history = vd.smooth_count(history, 0, history_size=3)
        assert avg == 10  # (10+20+0)/3

    def test_caps_history_length(self):
        history = [1, 2, 3]
        avg, history = vd.smooth_count(history, 4, history_size=3)
        assert history == [2, 3, 4]


class TestBoxToPercent:
    def test_converts_pixel_box_to_percentages(self):
        pct = vd.box_to_percent(10, 20, 60, 70, frame_w=100, frame_h=200)
        assert pct["x"] == 10.0
        assert pct["y"] == 10.0
        assert pct["width"] == 50.0
        assert pct["height"] == 25.0


class TestExtractDetections:
    def test_filters_non_vehicles_and_low_confidence(self):
        names = {0: "person", 2: "car", 5: "bus", 9: "traffic light"}
        boxes = [
            FakeBox(2, 0.9, (10, 10, 50, 50)),     # car, high conf -> kept
            FakeBox(0, 0.95, (0, 0, 20, 20)),      # person -> filtered
            FakeBox(5, 0.10, (60, 60, 100, 100)),  # bus, low conf -> filtered
            FakeBox(9, 0.99, (0, 0, 5, 5)),        # traffic light -> filtered
        ]
        results = [FakeResult(boxes, names)]
        dets = vd.extract_detections(results, frame_shape=(200, 200), new_size=(200, 200))
        assert len(dets) == 1
        assert dets[0]["class"] == "car"
        assert dets[0]["confidence"] == pytest.approx(0.9)

    def test_scales_boxes_back_to_original_frame_size(self):
        names = {2: "car"}
        boxes = [FakeBox(2, 0.9, (10, 10, 50, 50))]
        results = [FakeResult(boxes, names)]
        # Frame was downscaled 2x for inference; boxes must be scaled back up.
        dets = vd.extract_detections(results, frame_shape=(200, 200), new_size=(100, 100))
        x1, y1, x2, y2 = dets[0]["box_px"]
        assert (x1, y1, x2, y2) == (20.0, 20.0, 100.0, 100.0)

    def test_no_boxes_returns_empty_list(self):
        results = [FakeResult(None, {})]
        assert vd.extract_detections(results, frame_shape=(100, 100), new_size=(100, 100)) == []


class TestAnnotateEmergency:
    def test_flags_emergency_light_bar_and_leaves_plain_vehicle_alone(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[:, :] = (90, 90, 90)
        # Plain vehicle region: 20,20 -> 70,100 (left as gray, no light bar)
        # Emergency vehicle region: 100,20 -> 150,100 with a red/blue light bar on top
        light_h = 12
        frame[20:20 + light_h, 100:150] = (0, 0, 255)  # saturated red block

        detections = [
            {"box_px": (20, 20, 70, 100), "class": "car", "confidence": 0.9},
            {"box_px": (100, 20, 150, 100), "class": "truck", "confidence": 0.9},
        ]
        any_emergency = vd.annotate_emergency(frame, detections)
        assert any_emergency is True
        assert detections[0]["emergency"] is False
        assert detections[1]["emergency"] is True
        assert "emergency_score" in detections[0]

    def test_no_emergency_when_no_light_bar_present(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :] = (80, 80, 80)
        detections = [{"box_px": (10, 10, 60, 60), "class": "car", "confidence": 0.8}]
        assert vd.annotate_emergency(frame, detections) is False
        assert detections[0]["emergency"] is False


EMERGENCY_NAMES = {0: "ambulance", 1: "fire_truck", 2: "police"}


def _vehicle(box, cls="car"):
    return {"class": cls, "confidence": 0.9, "box_px": box}


class TestBoxIou:
    def test_identical_boxes(self):
        assert vd.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)

    def test_disjoint_boxes(self):
        assert vd.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    def test_half_overlap(self):
        # overlap 50, union 150
        assert vd.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


class TestExtractEmergencyBoxes:
    def test_scales_to_original_frame_and_filters_confidence(self):
        results = [FakeResult([
            FakeBox(0, 0.9, [10, 20, 110, 220]),
            FakeBox(2, 0.3, [0, 0, 50, 50]),      # below threshold
        ], EMERGENCY_NAMES)]
        boxes = vd.extract_emergency_boxes(results, frame_shape=(800, 1600), new_size=(800, 400),
                                           conf_threshold=0.5)
        assert len(boxes) == 1
        assert boxes[0]["class"] == "ambulance"
        assert boxes[0]["box_px"] == pytest.approx((20, 40, 220, 440))

    def test_no_boxes(self):
        assert vd.extract_emergency_boxes([FakeResult(None, EMERGENCY_NAMES)], (100, 100), (100, 100)) == []


class TestApplyEmergencyBoxes:
    def test_marks_the_overlapping_vehicle(self):
        dets = [_vehicle((0, 0, 100, 100), "truck"), _vehicle((300, 300, 400, 400))]
        ebox = {"class": "fire_truck", "confidence": 0.8, "box_px": (5, 5, 100, 100)}
        assert vd.apply_emergency_boxes(dets, [ebox], 1000, 1000) is True
        assert dets[0]["emergency"] is True
        assert dets[0]["emergency_class"] == "fire_truck"
        assert dets[0]["emergency_score"] == pytest.approx(0.8)
        assert dets[1]["emergency"] is False
        assert len(dets) == 2

    def test_unmatched_emergency_box_is_added_as_a_vehicle(self):
        dets = [_vehicle((0, 0, 100, 100))]
        ebox = {"class": "ambulance", "confidence": 0.7, "box_px": (500, 500, 600, 600)}
        assert vd.apply_emergency_boxes(dets, [ebox], 1000, 1000) is True
        assert len(dets) == 2
        added = dets[1]
        assert added["emergency"] is True and added["class"] == "ambulance"
        assert added["x"] == pytest.approx(50.0) and added["width"] == pytest.approx(10.0)

    def test_no_emergency_boxes_clears_flags(self):
        dets = [_vehicle((0, 0, 100, 100))]
        assert vd.apply_emergency_boxes(dets, [], 1000, 1000) is False
        assert dets[0]["emergency"] is False and dets[0]["emergency_score"] == 0.0

    def test_one_vehicle_matches_at_most_one_emergency_box(self):
        dets = [_vehicle((0, 0, 100, 100))]
        boxes = [
            {"class": "police", "confidence": 0.9, "box_px": (0, 0, 100, 100)},
            {"class": "ambulance", "confidence": 0.6, "box_px": (2, 2, 98, 98)},
        ]
        vd.apply_emergency_boxes(dets, boxes, 1000, 1000)
        assert dets[0]["emergency_class"] == "police"  # higher confidence wins
        assert len(dets) == 2                           # the other box becomes its own vehicle

    def test_low_overlap_does_not_match(self):
        dets = [_vehicle((0, 0, 100, 100))]
        ebox = {"class": "ambulance", "confidence": 0.9, "box_px": (80, 80, 180, 180)}
        vd.apply_emergency_boxes(dets, [ebox], 1000, 1000)
        assert dets[0]["emergency"] is False
        assert len(dets) == 2


class TestDebounceEmergency:
    def test_single_hit_is_not_enough(self):
        active, hist = vd.debounce_emergency([], True)
        assert active is False and hist == [True]

    def test_two_of_three_triggers(self):
        active, _ = vd.debounce_emergency([True, False], True)
        assert active is True

    def test_window_drops_old_hits(self):
        active, hist = vd.debounce_emergency([True, True, False], False)
        assert hist == [True, False, False]
        assert active is False

    def test_clears_after_vehicle_leaves(self):
        hist = []
        for hit in (True, True, True):
            active, hist = vd.debounce_emergency(hist, hit)
        assert active is True
        for hit in (False, False):
            active, hist = vd.debounce_emergency(hist, hit)
        assert active is False
