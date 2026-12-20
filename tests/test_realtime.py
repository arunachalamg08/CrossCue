"""Real-Time Pipeline, CameraManager Discovery, Lifecycle, and Disconnection Tests."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import AppSettings, SAMPLE_VIDEO_DIR
from modules.analytics import SessionMetrics
from modules.crossing_zone import CrossingZone
from modules.database import DatabaseManager
from modules.detection import YOLODetector
from modules.live_pipeline import RealtimeSafetyMonitor
from modules.risk_analysis import ConflictRiskEngine
from modules.tracking import ObjectTracker
from modules.video_input import (
    CameraDeviceInfo,
    CameraManager,
    VideoMetadata,
    check_webcam_available,
    discover_cameras,
    select_default_camera_index,
    validate_rtsp_url,
)
from modules.warning_system import VirtualWarningBeacon


def _build_monitor(tmp_path: Path) -> RealtimeSafetyMonitor:
    settings = AppSettings()
    settings.mute_audio = True
    detector = YOLODetector(model_name="yolo11n.onnx")
    tracker = ObjectTracker(history_len=20)
    zone = CrossingZone()
    risk_engine = ConflictRiskEngine(settings.risk_config)
    beacon = VirtualWarningBeacon(cooldown_sec=2.0, mute=True)
    db = DatabaseManager(db_path=tmp_path / "realtime_test.db")
    metrics = SessionMetrics()
    return RealtimeSafetyMonitor(
        detector=detector,
        tracker=tracker,
        crossing_zone=zone,
        risk_engine=risk_engine,
        beacon=beacon,
        db=db,
        session_metrics=metrics,
        settings=settings,
    )


def test_rtsp_url_validation_and_connection_error(tmp_path: Path):
    assert validate_rtsp_url("rtsp://192.168.1.50:554/stream")[0] is True
    assert validate_rtsp_url("http://192.168.1.50:8080/video")[0] is True
    ok, msg = validate_rtsp_url("invalid_camera_url")
    assert ok is False
    assert "Invalid stream URL" in msg

    mon = _build_monitor(tmp_path)
    ok_conn, _ = mon.connect_rtsp("bad_url")
    assert ok_conn is False
    assert mon.is_camera_open is False


def test_realtime_threaded_pipeline_lifecycle_and_stop(tmp_path: Path):
    """Verify continuous threaded capture + YOLO + ByteTrack + risk + beacon + clean stop."""
    sample_path = SAMPLE_VIDEO_DIR / "person_bicycle_car_sample.mp4"
    mon = _build_monitor(tmp_path)

    ok, msg = mon.connect_file(sample_path, display_name="sample_live.mp4")
    assert ok is True, msg
    assert mon.is_camera_open is True

    ok_start, msg_start = mon.start_monitoring()
    assert ok_start is True, msg_start
    assert mon.is_monitoring is True

    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        snap = mon.get_snapshot()
        if snap.total_analyzed_frames >= 6 and snap.unique_pedestrians >= 1:
            break
        time.sleep(0.15)

    snap = mon.get_snapshot()
    assert snap.total_analyzed_frames >= 1
    assert snap.annotated_frame_rgb is not None
    assert snap.processing_fps > 0.0
    assert snap.latency_ms > 0.0
    assert snap.risk_result is not None
    assert snap.beacon_level in ("LOW", "MEDIUM", "HIGH")

    mon.stop_camera()
    assert mon.is_monitoring is False
    assert mon.is_camera_open is False
    assert mon.get_snapshot().camera_status == "DISCONNECTED"


def test_camera_manager_lifecycle_invalid_index_no_duplicate_and_release():
    """Test CameraManager: discovery (0..3), open, resolution, frame read, invalid index, no duplicates, release."""
    mgr = CameraManager()
    assert mgr.is_connected() is False

    ok_neg, msg_neg = mgr.open_camera(camera_index=-1)
    assert ok_neg is False
    assert "unavailable" in msg_neg.lower() or "out of range" in msg_neg.lower()
    assert mgr.is_connected() is False

    class _MockCapture:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.opened = idx in (0, 2)
            self.released = False
            self.width = 640
            self.height = 480
            self.read_fails = False

        def isOpened(self) -> bool:
            return self.opened and not self.released

        def set(self, prop_id: int, value: float) -> bool:
            import cv2

            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                self.width = int(value)
            elif prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
                self.height = int(value)
            return True

        def get(self, prop_id: int) -> float:
            return 30.0

        def read(self):
            if not self.isOpened() or self.read_fails:
                return False, None
            return True, np.zeros((self.height, self.width, 3), dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    with patch("modules.video_input._open_webcam_capture", side_effect=lambda idx: _MockCapture(idx)):
        # 1. Discover indexes 0..3
        devs = mgr.discover_cameras(indexes=(0, 1, 2, 3))
        assert [d.index for d in devs] == [0, 1, 2, 3]
        assert devs[0].is_available is True
        assert devs[1].is_available is False
        assert devs[2].is_available is True
        assert devs[3].is_available is False
        # Selects secondary candidate (2) without assuming index 1 is always USB
        assert select_default_camera_index(devs) == 2

        # 2. Open camera #2 at 1280x720
        ok_open, msg_open = mgr.open_camera(camera_index=2, width=1280, height=720)
        assert ok_open is True, msg_open
        assert mgr.is_connected() is True
        assert mgr.get_status().width == 1280
        assert mgr.get_status().height == 720

        # 3. Read frame safely
        ok_f, frame, f_idx = mgr.read_frame()
        assert ok_f is True and frame is not None and frame.shape == (720, 1280, 3)
        assert f_idx == 1

        # 4. Re-opening another index closes prior handle (no duplicate camera sessions)
        first_cap = mgr._cap
        ok_open0, _ = mgr.open_camera(camera_index=0, width=1920, height=1080)
        assert ok_open0 is True
        assert first_cap.released is True
        assert mgr.get_status().camera_index == 0
        assert mgr.get_status().width == 1920 and mgr.get_status().height == 1080

        # 5. Discover while active skips re-opening index 0
        probed_during_active = []

        def tracked_open(idx: int):
            probed_during_active.append(idx)
            return _MockCapture(idx)

        with patch("modules.video_input._open_webcam_capture", side_effect=tracked_open):
            devs_active = mgr.discover_cameras(indexes=(0, 1, 2, 3))
        assert 0 not in probed_during_active
        assert devs_active[0].in_use is True

        # 6. Handle read failure / disconnect cleanly
        mgr._cap.read_fails = True
        ok_fail, f_fail, _ = mgr.read_frame()
        assert ok_fail is False and f_fail is None
        assert mgr.is_connected() is False

        # 7. Close camera releases VideoCapture cleanly
        active_cap = mgr._cap
        mgr.close_camera()
        assert active_cap.released is True
        assert mgr.is_connected() is False


def test_camera_discovery_avoids_active_session_and_honors_preference():
    """Verify discover_cameras skips active index and select_default_camera_index honors preference."""
    devices_two = [
        CameraDeviceInfo(index=0, label="Camera #0", is_available=True, resolution="640x480"),
        CameraDeviceInfo(index=1, label="Camera #1", is_available=False),
        CameraDeviceInfo(index=2, label="Camera #2", is_available=False),
        CameraDeviceInfo(index=3, label="Camera #3", is_available=True, resolution="1280x720"),
    ]
    assert select_default_camera_index(devices_two) == 3
    assert select_default_camera_index(devices_two, preferred_index=0) == 0

    probed_indexes = []

    class _FakeCap:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def isOpened(self) -> bool:
            return self.idx == 3

        def read(self):
            return (True, np.zeros((480, 640, 3), dtype=np.uint8)) if self.idx == 3 else (False, None)

        def release(self) -> None:
            pass

    with patch("modules.video_input._open_webcam_capture", side_effect=lambda i: (probed_indexes.append(i) or _FakeCap(i))):
        found = discover_cameras(indexes=(0, 1, 2, 3), active_index=0, active_resolution="640x480")

    assert 0 not in probed_indexes
    assert probed_indexes == [1, 2, 3]
    assert found[0].in_use is True and found[0].status_text == "Available (Active)"
    assert found[3].is_available is True


def test_stop_monitoring_releases_live_webcam_cleanly(tmp_path: Path):
    """Verify stop_monitoring releases live webcam handles properly."""
    mon = _build_monitor(tmp_path)
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)

    class _LiveFakeCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return not self.released

        def read(self):
            if self.released:
                return False, None
            time.sleep(0.02)
            return True, dummy

        def release(self) -> None:
            self.released = True

    fake_cap = _LiveFakeCap()
    mon.video_manager._camera_mgr._cap = fake_cap
    mon.video_manager._camera_mgr._connected = True
    mon.video_manager._camera_mgr._camera_index = 2
    mon.video_manager._connection_params = {"type": "webcam", "camera_index": 2, "target_width": 640, "target_height": 480}
    mon.video_manager._metadata = VideoMetadata("Camera #2", "webcam", 320, 240, 25.0, 0, 0.0)

    ok_s, _ = mon.start_monitoring()
    assert ok_s is True
    time.sleep(0.15)
    mon.stop_monitoring()

    assert mon.is_monitoring is False
    assert mon.is_camera_open is False
    assert fake_cap.released is True
    assert mon.get_snapshot().camera_status == "DISCONNECTED"


def test_camera_disconnection_handled_gracefully(tmp_path: Path):
    """Simulate a live webcam disconnecting mid-stream and exhausting reconnects."""
    mon = _build_monitor(tmp_path)
    mon.update_runtime_options(frame_skip=1)
    mon._runtime_cfg.max_reconnect_attempts = 2

    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    call_count = {"n": 0}

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            call_count["n"] += 1
            if call_count["n"] <= 2:
                return True, dummy_frame
            return False, None

        def release(self) -> None:
            pass

    mon.video_manager._camera_mgr._cap = _FakeCap()
    mon.video_manager._camera_mgr._connected = True
    mon.video_manager._camera_mgr._camera_index = 0
    mon.video_manager._metadata = VideoMetadata(
        source_name="Camera #0",
        source_type="webcam",
        width=320,
        height=240,
        fps=25.0,
        total_frames=0,
        duration_sec=0.0,
    )

    with (
        patch.object(mon.video_manager, "reconnect", return_value=(False, "Camera unplugged")),
        patch.object(mon.video_manager, "release", wraps=mon.video_manager.release) as mock_release,
    ):
        ok_start, _ = mon.start_monitoring()
        assert ok_start is True

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if not mon.is_monitoring and mon.get_snapshot().camera_status == "DISCONNECTED":
                break
            time.sleep(0.1)

        snap = mon.get_snapshot()
        assert snap.camera_status == "DISCONNECTED"
        assert snap.last_error is not None
        assert mock_release.called


def test_live_webcam_when_hardware_available(tmp_path: Path):
    """End-to-end real webcam test (runs live frames when host camera index 0 is available)."""
    avail, _ = check_webcam_available(0)
    if not avail:
        return

    mon = _build_monitor(tmp_path)
    ok, msg = mon.connect_webcam(camera_index=0, width=640, height=480)
    assert ok is True, msg
    assert mon.is_camera_open is True

    ok_start, _ = mon.start_monitoring()
    assert ok_start is True

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        snap = mon.get_snapshot()
        if snap.total_analyzed_frames >= 3:
            break
        time.sleep(0.15)

    snap = mon.get_snapshot()
    assert snap.total_analyzed_frames >= 3
    assert snap.annotated_frame_rgb is not None
    assert snap.capture_fps > 0.0
    assert snap.processing_fps > 0.0

    mon.stop_camera()
    assert mon.is_monitoring is False
    assert mon.is_camera_open is False


def test_task3_yolo_bytetrack_pipeline_centers_trails_zero_detections_and_single_model(tmp_path: Path):
    """Verify USB/stream -> single YOLO model -> ByteTrack persistent IDs, centers, trails, zero-det stability."""
    import cv2

    mon = _build_monitor(tmp_path)
    det_session_id = id(mon._detector.ort_session or mon._detector.model)

    cap = cv2.VideoCapture(str(SAMPLE_VIDEO_DIR / "person_bicycle_car_sample.mp4"))
    real_frames = []
    idx = 0
    while len(real_frames) < 12:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if idx % 3 == 0:
            real_frames.append(fr)
        idx += 1
    cap.release()
    assert len(real_frames) >= 8

    blank_frame = np.zeros_like(real_frames[0])
    feed_frames = [blank_frame] + real_frames + [blank_frame]
    feed_pos = {"i": 0}

    class _MockUSBCam:
        def isOpened(self) -> bool:
            return True

        def read(self):
            i = feed_pos["i"]
            if i >= len(feed_frames):
                return False, None
            feed_pos["i"] += 1
            return True, feed_frames[i]

        def release(self) -> None:
            pass

    mon.video_manager._camera_mgr._cap = _MockUSBCam()
    mon.video_manager._camera_mgr._connected = True
    mon.video_manager._camera_mgr._camera_index = 1
    mon.video_manager._metadata = VideoMetadata("Camera #1", "webcam", real_frames[0].shape[1], real_frames[0].shape[0], 25.0, 0, 0.0)

    # Zero-detection frame handled stably
    ok0, _ = mon.step_once()
    assert ok0 is True
    snap0 = mon.get_snapshot()
    assert snap0.det_summary.total_objects == 0
    assert snap0.tracks == []
    assert snap0.annotated_frame_rgb is not None

    max_trail = 0
    seen_ids = set()
    for _ in range(len(real_frames)):
        ok_step, _ = mon.step_once()
        assert ok_step is True
        snap = mon.get_snapshot()
        assert snap.inference_ms > 0.0
        assert snap.latency_ms >= snap.inference_ms
        assert snap.processing_fps > 0.0
        for tr in snap.tracks:
            seen_ids.add(tr.track_id)
            assert tr.center_px[0] > 0 and tr.center_px[1] > 0
            assert len(tr.history) >= 1
            max_trail = max(max_trail, len(tr.history))

    assert id(mon._detector.ort_session or mon._detector.model) == det_session_id
    assert len(seen_ids) >= 1
    assert max_trail >= 2

    ok_last, _ = mon.step_once()
    assert ok_last is True
    assert mon.get_snapshot().det_summary.total_objects == 0

    mon.stop_camera()
    assert mon.is_camera_open is False
