"""
Flask API integration tests against the REAL backend/app.py: real YOLO model,
real signal controller, temp upload folder -- nothing mocked.
Uses tiny synthetic videos so real inference stays fast.
"""
import importlib
import os
import sys
import time

import cv2
import numpy as np
import pytest


def make_synthetic_video(path, frames=15, size=(64, 64), fps=10):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), fill_value=(i * 5) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


@pytest.fixture(scope="module")
def stms_app(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("stms_api_test")
    os.environ["STMS_UPLOAD_FOLDER"] = str(tmp_dir / "uploads")

    # Force a fresh import so it picks up the temp upload folder above, even if
    # another test module already imported it.
    sys.modules.pop("app", None)
    app_module = importlib.import_module("app")

    yield app_module

    app_module.analysis_running = False
    time.sleep(0.2)
    for cap in list(app_module.video_caps.values()):
        if cap:
            cap.release()


@pytest.fixture()
def client(stms_app):
    stms_app.app.config["TESTING"] = True
    return stms_app.app.test_client()


class TestBasicEndpoints:
    def test_status_endpoint_before_any_lanes(self, client):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "analysis_running" in data
        assert "lanes" in data
        assert "signal_controller" in data
        assert "firebase_enabled" in data



class TestVideoUploadAndSourceConfig:
    def test_upload_video_registers_lane(self, client, tmp_path):
        video_path = str(tmp_path / "lane1.mp4")
        make_synthetic_video(video_path)

        with open(video_path, "rb") as f:
            resp = client.post(
                "/api/upload-video",
                data={"video": (f, "lane1.mp4"), "lane_id": "1"},
                content_type="multipart/form-data",
            )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert data["lane_id"] == 1

    def test_upload_without_lane_id_fails(self, client, tmp_path):
        video_path = str(tmp_path / "lane2.mp4")
        make_synthetic_video(video_path)
        with open(video_path, "rb") as f:
            resp = client.post(
                "/api/upload-video",
                data={"video": (f, "lane2.mp4")},
                content_type="multipart/form-data",
            )
        assert resp.status_code == 400

    def test_set_camera_source_rejects_unopenable_index(self, client):
        resp = client.post("/api/set-camera-source", json={
            "lane_id": 4, "source_type": "camera", "source": 91,
        })
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_set_camera_source_requires_fields(self, client):
        resp = client.post("/api/set-camera-source", json={"lane_id": 2})
        assert resp.status_code == 400


class TestAnalysisLifecycle:
    def test_start_analysis_requires_four_lanes(self, client, stms_app):
        stms_app.lanes.clear()
        resp = client.post("/api/start-analysis")
        assert resp.status_code == 400

    def test_full_pipeline_runs_and_ticks_signal_controller(self, client, stms_app, tmp_path):
        stms_app.lanes.clear()
        stms_app.analysis_running = False

        for lane_id in (1, 2, 3, 4):
            video_path = str(tmp_path / f"lane{lane_id}.mp4")
            make_synthetic_video(video_path)
            with open(video_path, "rb") as f:
                resp = client.post(
                    "/api/upload-video",
                    data={"video": (f, f"lane{lane_id}.mp4"), "lane_id": str(lane_id)},
                    content_type="multipart/form-data",
                )
            assert resp.status_code == 200

        resp = client.post("/api/start-analysis")
        assert resp.status_code == 200
        assert resp.get_json()["success"] is True

        # Give the background worker real time to run YOLO + tick the signal controller.
        deadline = time.time() + 15
        saw_green = False
        while time.time() < deadline:
            status = client.get("/api/status").get_json()
            if any(l["phase"] == "GREEN" for l in status["lanes"]):
                saw_green = True
                break
            time.sleep(0.5)

        assert saw_green, "expected at least one lane to reach GREEN phase"

        stop_resp = client.post("/api/stop-analysis")
        assert stop_resp.get_json()["success"] is True

    def test_reset_stops_analysis_and_clears_lanes(self, client, stms_app, tmp_path):
        stms_app.lanes.clear()
        stms_app.analysis_running = False

        uploaded = []
        for lane_id in (1, 2, 3, 4):
            video_path = str(tmp_path / f"reset{lane_id}.mp4")
            make_synthetic_video(video_path)
            with open(video_path, "rb") as f:
                resp = client.post(
                    "/api/upload-video",
                    data={"video": (f, f"reset{lane_id}.mp4"), "lane_id": str(lane_id)},
                    content_type="multipart/form-data",
                )
            assert resp.status_code == 200
            uploaded.append(stms_app.lanes[lane_id]["source"])

        assert client.post("/api/start-analysis").status_code == 200
        time.sleep(1)

        resp = client.post("/api/reset")
        assert resp.status_code == 200
        assert resp.get_json()["success"] is True

        status = client.get("/api/status").get_json()
        assert status["analysis_running"] is False
        assert status["lanes"] == []
        assert stms_app.video_caps == {}
        assert not any(os.path.exists(p) for p in uploaded), "uploaded videos should be deleted"
        assert stms_app.signal_controller.lane_ids == [1, 2, 3, 4]

        # The user can configure lanes and start again after a reset.
        video_path = str(tmp_path / "again.mp4")
        make_synthetic_video(video_path)
        with open(video_path, "rb") as f:
            resp = client.post(
                "/api/upload-video",
                data={"video": (f, "again.mp4"), "lane_id": "1"},
                content_type="multipart/form-data",
            )
        assert resp.status_code == 200
