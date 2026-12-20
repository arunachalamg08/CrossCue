"""Tests for Video Input and AI Object Detection modules (including Scenario 6)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import SAMPLE_VIDEO_DIR
from modules.detection import YOLODetector
from modules.video_input import VideoInputManager, resize_frame_for_inference, validate_video_extension


def test_video_extension_validation():
    assert validate_video_extension("traffic.mp4")[0] is True
    assert validate_video_extension("road.AVI")[0] is True
    assert validate_video_extension("clip.mov")[0] is True
    ok, msg = validate_video_extension("notes.txt")
    assert ok is False
    assert "Unsupported video format" in msg


def test_invalid_video_and_unavailable_webcam(tmp_path: Path):
    vm = VideoInputManager()
    # Non-existent file
    ok, msg = vm.open_file(tmp_path / "missing.mp4")
    assert ok is False
    assert "not found" in msg.lower()

    # Corrupted mp4 file
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"not a valid video payload")
    ok, msg = vm.open_file(bad_mp4)
    assert ok is False

    # Unavailable high webcam index
    ok_cam, msg_cam = vm.open_webcam(camera_index=99)
    assert ok_cam is False
    assert "unavailable" in msg_cam.lower() or "cannot access" in msg_cam.lower()


def test_missing_model_weights_graceful_error():
    det = YOLODetector(model_name="nonexistent_weights_xyz.onnx")
    assert det.is_ready is False
    assert det.load_error is not None
    detections, summary = det.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert detections == []
    assert summary.total_objects == 0


def test_scenario_6_blank_video_stability(tmp_path: Path):
    """Scenario 6: Video contains no detectable objects -> stable & zero detections."""
    blank_path = tmp_path / "blank_road.avi"
    writer = cv2.VideoWriter(str(blank_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    vm = VideoInputManager()
    ok, _ = vm.open_file(blank_path)
    assert ok is True

    det = YOLODetector(model_name="yolo11n.onnx")
    assert det.is_ready is True

    for _ in range(5):
        ret, frame, _ = vm.read_frame()
        if not ret:
            break
        resized, scale = resize_frame_for_inference(frame, 320)
        assert scale == 1.0
        detections, summary = det.detect(resized, conf_threshold=0.35)
        assert detections == []
        assert summary.total_objects == 0
    vm.release()


def test_real_yolo_detection_on_sample_video():
    """Verify real YOLO model detects road users in the sample traffic video."""
    sample_path = SAMPLE_VIDEO_DIR / "person_bicycle_car_sample.mp4"
    assert sample_path.exists(), f"Missing sample video at {sample_path}"

    vm = VideoInputManager()
    ok, _ = vm.open_file(sample_path)
    assert ok is True

    det = YOLODetector(model_name="yolo11n.onnx")
    assert det.is_ready is True

    total_found = 0
    for _ in range(30):
        ret, frame, _ = vm.read_frame(frame_skip=5)
        if not ret or frame is None:
            break
        detections, summary = det.detect(frame, conf_threshold=0.30)
        total_found += summary.total_objects
        for d in detections:
            assert d.class_name in {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
            assert 0.0 <= d.confidence <= 1.0
    vm.release()
    assert total_found > 0
