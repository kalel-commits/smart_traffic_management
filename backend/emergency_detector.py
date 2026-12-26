"""
Emergency vehicle classifier.

YOLO11's pretrained COCO weights (yolo11n.pt) have no ambulance / police / fire-truck
class -- only generic 'car', 'bus', 'truck', 'motorcycle', 'bicycle' -- so emergency
vehicles cannot be identified by reading the YOLO class label. This module implements
a genuine second-stage classifier that runs on the pixels YOLO already localized: it
looks for the high-saturation red/blue light-bar signature concentrated in the upper
portion of a detected vehicle's bounding box, which is how emergency vehicles are
visually distinguished from ordinary traffic in a video frame.

This is a deterministic, testable computer-vision heuristic (HSV color-mask analysis),
not a random simulation and not a manual override -- it runs on every vehicle crop
that YOLO detects and only reports positive when the pixel evidence supports it.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only when cv2 truly missing
    cv2 = None

# HSV ranges for saturated red (wraps 0/180) and blue, tuned for emergency light bars
# (bright, highly saturated, unlike typical vehicle paint).
RED_LOWER_1 = (0, 130, 110)
RED_UPPER_1 = (10, 255, 255)
RED_LOWER_2 = (170, 130, 110)
RED_UPPER_2 = (180, 255, 255)
BLUE_LOWER = (100, 130, 110)
BLUE_UPPER = (130, 255, 255)


@dataclass
class EmergencyClassification:
    is_emergency: bool
    signal_ratio: float
    red_ratio: float
    blue_ratio: float


def _mask_ratio(hsv_region: "np.ndarray", lower: Tuple[int, int, int], upper: Tuple[int, int, int]) -> Tuple["np.ndarray", float]:
    mask = cv2.inRange(hsv_region, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    ratio = float(np.count_nonzero(mask)) / float(mask.size) if mask.size else 0.0
    return mask, ratio


def _signal_ratios(hsv_region: "np.ndarray") -> Tuple[float, float, float]:
    _, red_ratio_1 = _mask_ratio(hsv_region, RED_LOWER_1, RED_UPPER_1)
    _, red_ratio_2 = _mask_ratio(hsv_region, RED_LOWER_2, RED_UPPER_2)
    _, blue_ratio = _mask_ratio(hsv_region, BLUE_LOWER, BLUE_UPPER)
    red_ratio = red_ratio_1 + red_ratio_2
    return red_ratio + blue_ratio, red_ratio, blue_ratio


def classify_crop(crop_bgr: "np.ndarray", top_fraction: float = 0.22,
                   signal_ratio_threshold: float = 0.02,
                   concentration_factor: float = 1.8) -> EmergencyClassification:
    """
    Classify a single vehicle crop (BGR, as sliced straight out of a YOLO detection box).

    A light bar is a small, distinctly-colored strip on an otherwise differently
    colored vehicle body. Red and blue are checked for concentration SEPARATELY
    (not summed) against the top band vs. the rest of the vehicle body -- this
    matters in practice: a blue-bodied vehicle (e.g. many buses) has blue spread
    fairly evenly over its whole body, which would swamp a combined red+blue ratio
    even when there's a real, sharply concentrated RED light-bar signal at the top.
    Checking each color's own top-vs-body concentration independently catches that
    case (flare on either color alone is enough) while still rejecting a vehicle
    that's uniformly one saturated color top-to-bottom (car body paint).
    """
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for emergency vehicle classification")

    if crop_bgr is None or crop_bgr.size == 0:
        return EmergencyClassification(False, 0.0, 0.0, 0.0)

    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return EmergencyClassification(False, 0.0, 0.0, 0.0)

    top_h = max(1, int(h * top_fraction))
    top_region = crop_bgr[0:top_h, :]
    body_region = crop_bgr[top_h:, :]

    top_hsv = cv2.cvtColor(top_region, cv2.COLOR_BGR2HSV)
    _, top_red, top_blue = _signal_ratios(top_hsv)

    if body_region.size > 0:
        body_hsv = cv2.cvtColor(body_region, cv2.COLOR_BGR2HSV)
        _, body_red, body_blue = _signal_ratios(body_hsv)
    else:
        body_red = body_blue = 0.0

    def _concentrated(top_ratio, body_ratio):
        return top_ratio >= signal_ratio_threshold and (
            body_ratio <= 1e-6 or top_ratio >= body_ratio * concentration_factor
        )

    is_emergency = _concentrated(top_red, body_red) or _concentrated(top_blue, body_blue)

    return EmergencyClassification(
        is_emergency=is_emergency,
        signal_ratio=top_red + top_blue,
        red_ratio=top_red,
        blue_ratio=top_blue,
    )


def crop_box(frame_bgr: "np.ndarray", x1: float, y1: float, x2: float, y2: float) -> "np.ndarray":
    """Slice a detection box (in original-frame pixel coordinates) out of a frame."""
    h, w = frame_bgr.shape[:2]
    xi1, yi1 = max(0, int(x1)), max(0, int(y1))
    xi2, yi2 = min(w, int(x2)), min(h, int(y2))
    if xi2 <= xi1 or yi2 <= yi1:
        return np.empty((0, 0, 3), dtype=frame_bgr.dtype)
    return frame_bgr[yi1:yi2, xi1:xi2]


def is_emergency_vehicle(frame_bgr: "np.ndarray", box_xyxy: Tuple[float, float, float, float]) -> EmergencyClassification:
    """Convenience wrapper: crop a box out of a full frame and classify it."""
    x1, y1, x2, y2 = box_xyxy
    crop = crop_box(frame_bgr, x1, y1, x2, y2)
    return classify_crop(crop)
