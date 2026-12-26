"""
Vehicle detection helpers built on top of YOLO11 (Ultralytics) output.

Everything in here that touches actual pixels is a plain function so it can be unit
tested without spinning up a live camera or the full Flask app: the YOLO model and
video frame are always passed in, never constructed internally.
"""
from typing import Dict, List, Optional, Tuple

from emergency_detector import classify_crop, crop_box

# COCO class indices that YOLO11's pretrained weights can actually output for vehicles.
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck
VEHICLE_CLASS_NAMES = {"bicycle", "car", "motorcycle", "bus", "truck"}

DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45
DEFAULT_IMG_SIZE = 832

# Fine-tuned emergency-vehicle detector (training/train.py). Class names it outputs.
EMERGENCY_CLASS_NAMES = ("ambulance", "fire_truck", "police")
EMERGENCY_IMG_SIZE = 640          # the size it was trained at
EMERGENCY_CONF_THRESHOLD = 0.5    # chosen on the validation split (training/evaluate.py)
EMERGENCY_MATCH_IOU = 0.3         # emergency box <-> vehicle box overlap to count as the same vehicle
EMERGENCY_WINDOW = 3              # debounce: look at the last N analysed frames ...
EMERGENCY_MIN_HITS = 2            # ... and require at least this many with a detection


def is_vehicle_class(cls_id: int, class_name: str) -> bool:
    """True if a YOLO class id/name corresponds to a vehicle COCO can actually detect."""
    return cls_id in VEHICLE_CLASS_IDS or class_name.lower() in VEHICLE_CLASS_NAMES


def resize_dims_for_inference(width: int, height: int, max_size: int = DEFAULT_IMG_SIZE) -> Tuple[int, int]:
    """Compute YOLO-friendly (multiple-of-32) inference dimensions, preserving aspect ratio."""
    if width <= max_size and height <= max_size:
        return width, height
    scale = min(max_size / width, max_size / height)
    new_width = max(32, (int(width * scale) // 32) * 32)
    new_height = max(32, (int(height * scale) // 32) * 32)
    return new_width, new_height


def scale_box(x1: float, y1: float, x2: float, y2: float, scale_x: float, scale_y: float) -> Tuple[float, float, float, float]:
    return x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y


def box_to_percent(x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int) -> Dict[str, float]:
    return {
        "x": float(x1 / frame_w * 100),
        "y": float(y1 / frame_h * 100),
        "width": float((x2 - x1) / frame_w * 100),
        "height": float((y2 - y1) / frame_h * 100),
    }


def smooth_count(history: List[int], new_count: int, history_size: int) -> Tuple[int, List[int]]:
    """Append new_count to history (capped at history_size), return (average, updated_history)."""
    history = list(history)
    history.append(new_count)
    if len(history) > history_size:
        history = history[-history_size:]
    smoothed = int(sum(history) / len(history))
    return smoothed, history


def extract_detections(results, frame_shape: Tuple[int, int], new_size: Tuple[int, int],
                        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
                        class_names: Optional[Dict[int, str]] = None) -> List[Dict]:
    """
    Turn raw Ultralytics `results` (as returned by `model(frame, ...)`) into a list of
    vehicle detection dicts in ORIGINAL-frame pixel coordinates. Non-vehicle classes and
    low-confidence boxes are filtered out. Pure w.r.t. its inputs -- no I/O, no model calls
    -- so it can be unit tested by handing it fake result objects.
    """
    original_height, original_width = frame_shape
    new_width, new_height = new_size
    scale_x = original_width / new_width
    scale_y = original_height / new_height

    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        names = class_names if class_names is not None else result.names
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = names[cls_id].lower()

            if not is_vehicle_class(cls_id, class_name):
                continue
            if conf < conf_threshold:
                continue

            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            x1, y1, x2, y2 = scale_box(x1, y1, x2, y2, scale_x, scale_y)

            detections.append({
                "class": class_name,
                "confidence": conf,
                "box_px": (x1, y1, x2, y2),
                **box_to_percent(x1, y1, x2, y2, original_width, original_height),
            })
    return detections


def annotate_emergency(frame_bgr, detections: List[Dict]) -> bool:
    """
    Run the second-stage emergency-vehicle classifier on every detection's crop from the
    ORIGINAL frame. Mutates each detection dict in place with 'emergency' (bool) and
    'emergency_score' (float). Returns True if any detection in the frame is emergency.
    """
    lane_has_emergency = False
    for det in detections:
        x1, y1, x2, y2 = det["box_px"]
        crop = crop_box(frame_bgr, x1, y1, x2, y2)
        result = classify_crop(crop)
        det["emergency"] = result.is_emergency
        det["emergency_score"] = round(result.signal_ratio, 4)
        if result.is_emergency:
            lane_has_emergency = True
    return lane_has_emergency


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def extract_emergency_boxes(results, frame_shape: Tuple[int, int], new_size: Tuple[int, int],
                            conf_threshold: float = EMERGENCY_CONF_THRESHOLD) -> List[Dict]:
    """
    Turn raw results from the fine-tuned emergency model into dicts in ORIGINAL-frame
    pixel coordinates: {'class', 'confidence', 'box_px'}. Pure, like extract_detections.
    """
    original_height, original_width = frame_shape
    new_width, new_height = new_size
    scale_x = original_width / new_width
    scale_y = original_height / new_height

    boxes_out = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            class_name = result.names[int(box.cls[0])].lower()
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            boxes_out.append({
                "class": class_name,
                "confidence": conf,
                "box_px": scale_box(x1, y1, x2, y2, scale_x, scale_y),
            })
    return boxes_out


def apply_emergency_boxes(detections: List[Dict], emergency_boxes: List[Dict], frame_w: int, frame_h: int,
                          match_iou: float = EMERGENCY_MATCH_IOU) -> bool:
    """
    Mark vehicle detections that the emergency model also found. Mutates `detections`:
    every vehicle gets 'emergency' (bool) and 'emergency_score' (float); a matched one
    also gets 'emergency_class'. An emergency box that overlaps no vehicle box (the
    COCO model missed that vehicle) is appended as a new detection, so it is counted
    too. Returns True if the frame contains any emergency vehicle.
    """
    for det in detections:
        det["emergency"] = False
        det["emergency_score"] = 0.0

    for ebox in sorted(emergency_boxes, key=lambda e: e["confidence"], reverse=True):
        best, best_iou = None, match_iou
        for det in detections:
            if det["emergency"]:
                continue
            iou = box_iou(det["box_px"], ebox["box_px"])
            if iou >= best_iou:
                best, best_iou = det, iou
        if best is not None:
            best["emergency"] = True
            best["emergency_class"] = ebox["class"]
            best["emergency_score"] = round(ebox["confidence"], 4)
        else:
            x1, y1, x2, y2 = ebox["box_px"]
            detections.append({
                "class": ebox["class"],
                "confidence": ebox["confidence"],
                "box_px": ebox["box_px"],
                "emergency": True,
                "emergency_class": ebox["class"],
                "emergency_score": round(ebox["confidence"], 4),
                **box_to_percent(x1, y1, x2, y2, frame_w, frame_h),
            })
    return any(det["emergency"] for det in detections)


def debounce_emergency(history: List[bool], hit: bool, window: int = EMERGENCY_WINDOW,
                       min_hits: int = EMERGENCY_MIN_HITS) -> Tuple[bool, List[bool]]:
    """
    Append this frame's result and report an emergency only if at least `min_hits` of
    the last `window` analysed frames had one. One stray false detection then cannot
    preempt the signal. Returns (lane_has_emergency, updated_history).
    """
    history = (list(history) + [bool(hit)])[-window:]
    return sum(history) >= min_hits, history
