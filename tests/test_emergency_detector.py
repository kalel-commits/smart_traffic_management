"""
Tests for the emergency-vehicle heuristic classifier (backend/emergency_detector.py).
Uses synthetic images with a known color signature rather than real photos, so the
test is fast and deterministic while still exercising the real pixel-analysis code
(not a mock).
"""
import numpy as np
import pytest

from emergency_detector import classify_crop, crop_box, is_emergency_vehicle


def make_plain_vehicle_crop(height=100, width=60, color_bgr=(90, 90, 90)):
    """A uniform gray box: what an ordinary car/bus/truck crop typically looks like."""
    crop = np.zeros((height, width, 3), dtype=np.uint8)
    crop[:, :] = color_bgr
    return crop


def make_emergency_light_bar_crop(height=100, width=60, base_color_bgr=(200, 200, 200)):
    """A light vehicle body with a concentrated red+blue light-bar block on the roof
    (top of the box) -- the visual signature the classifier looks for."""
    crop = np.zeros((height, width, 3), dtype=np.uint8)
    crop[:, :] = base_color_bgr
    light_bar_height = max(2, int(height * 0.15))
    half = width // 2
    # BGR: pure saturated red on the left half of the light bar
    crop[0:light_bar_height, 0:half] = (0, 0, 255)
    # BGR: pure saturated blue on the right half
    crop[0:light_bar_height, half:width] = (255, 0, 0)
    return crop


class TestClassifyCrop:
    def test_plain_vehicle_is_not_emergency(self):
        result = classify_crop(make_plain_vehicle_crop())
        assert result.is_emergency is False

    def test_red_blue_light_bar_is_emergency(self):
        result = classify_crop(make_emergency_light_bar_crop())
        assert result.is_emergency is True
        assert result.signal_ratio > 0.0
        assert result.red_ratio > 0.0
        assert result.blue_ratio > 0.0

    def test_empty_crop_is_not_emergency(self):
        result = classify_crop(np.empty((0, 0, 3), dtype=np.uint8))
        assert result.is_emergency is False

    def test_none_crop_is_not_emergency(self):
        result = classify_crop(None)
        assert result.is_emergency is False

    def test_tiny_crop_does_not_crash(self):
        result = classify_crop(np.zeros((2, 2, 3), dtype=np.uint8))
        assert result.is_emergency is False

    def test_light_bar_below_threshold_ratio_is_not_flagged(self):
        # A single-pixel fleck of red is not a real light bar signature.
        crop = make_plain_vehicle_crop(height=100, width=100)
        crop[0, 0] = (0, 0, 255)
        result = classify_crop(crop, signal_ratio_threshold=0.05)
        assert result.is_emergency is False

    def test_ordinary_red_car_paint_is_not_automatically_flagged(self):
        # Ordinary (less saturated / less bright) red car paint should not trigger
        # the same as a saturated emergency light bar.
        dull_red = make_plain_vehicle_crop(color_bgr=(60, 50, 140))  # muted, not fully saturated
        result = classify_crop(dull_red)
        assert result.is_emergency is False


class TestCropBox:
    def test_crop_box_extracts_correct_region(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        frame[10:50, 20:80] = (1, 2, 3)
        crop = crop_box(frame, 20, 10, 80, 50)
        assert crop.shape == (40, 60, 3)
        assert tuple(crop[0, 0]) == (1, 2, 3)

    def test_crop_box_clamps_to_frame_bounds(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = crop_box(frame, -10, -10, 200, 200)
        assert crop.shape[0] <= 100 and crop.shape[1] <= 100

    def test_degenerate_box_returns_empty(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        crop = crop_box(frame, 50, 50, 50, 50)
        assert crop.size == 0


class TestIsEmergencyVehicle:
    def test_full_pipeline_on_synthetic_frame(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[:, :] = (90, 90, 90)
        light_bar_crop = make_emergency_light_bar_crop(height=80, width=50)
        frame[20:100, 20:70] = light_bar_crop
        result = is_emergency_vehicle(frame, (20, 20, 70, 100))
        assert result.is_emergency is True

    def test_full_pipeline_plain_vehicle_negative(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[:, :] = (90, 90, 90)
        result = is_emergency_vehicle(frame, (20, 20, 70, 100))
        assert result.is_emergency is False
