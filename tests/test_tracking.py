"""Tests for ByteTrack Object Tracking module."""

from __future__ import annotations

from config import SAMPLE_VIDEO_DIR
from modules.detection import Detection, YOLODetector
from modules.tracking import ObjectTracker, SciPyByteTrack
from modules.video_input import VideoInputManager


def _make_det(cls_id: int, cls_name: str, cat: str, motorized: bool, x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> Detection:
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    return Detection(
        class_id=cls_id,
        class_name=cls_name,
        category=cat,
        is_motorized=motorized,
        confidence=conf,
        bbox_xyxy=(x1, y1, x2, y2),
        center_xy=(cx, cy),
        foot_xy=(cx, y2),
    )


def test_scipy_bytetrack_persistent_ids_and_occlusion():
    """Verify persistent track IDs across movement and brief occlusion."""
    bt = SciPyByteTrack(high_thresh=0.35, low_thresh=0.15, match_iou_thresh=0.20, track_buffer=5)

    # Frame 1: person + motorcycle
    d1 = [
        _make_det(0, "person", "pedestrian", False, 100, 200, 140, 300),
        _make_det(3, "motorcycle", "two_wheeler", True, 400, 220, 480, 300),
    ]
    out1 = bt.update(d1, frame_idx=1)
    ids1 = {det.class_name: tid for tid, det in out1}
    assert len(ids1) == 2

    # Frame 2: slightly shifted (IoU high)
    d2 = [
        _make_det(0, "person", "pedestrian", False, 106, 200, 146, 300),
        _make_det(3, "motorcycle", "two_wheeler", True, 388, 220, 468, 300),
    ]
    out2 = bt.update(d2, frame_idx=2)
    ids2 = {det.class_name: tid for tid, det in out2}
    assert ids2["person"] == ids1["person"]
    assert ids2["motorcycle"] == ids1["motorcycle"]

    # Frame 3: motorcycle temporarily disappears (occlusion)
    d3 = [_make_det(0, "person", "pedestrian", False, 112, 200, 152, 300)]
    bt.update(d3, frame_idx=3)

    # Frame 4: motorcycle reappears near Kalman-predicted position
    d4 = [
        _make_det(0, "person", "pedestrian", False, 118, 200, 158, 300),
        _make_det(3, "motorcycle", "two_wheeler", True, 364, 220, 444, 300),
    ]
    out4 = bt.update(d4, frame_idx=4)
    ids4 = {det.class_name: tid for tid, det in out4}
    assert ids4["person"] == ids1["person"]
    assert ids4["motorcycle"] == ids1["motorcycle"]


def test_real_video_tracking_produces_consistent_ids_and_trajectories():
    """Run ObjectTracker on real sample video and verify trajectories & unique IDs."""
    sample_path = SAMPLE_VIDEO_DIR / "person_bicycle_car_sample.mp4"
    vm = VideoInputManager()
    assert vm.open_file(sample_path)[0] is True

    det = YOLODetector(model_name="yolo11n.onnx")
    tracker = ObjectTracker(history_len=20)

    max_hist_len = 0
    for _ in range(45):
        ok, frame, f_idx = vm.read_frame(frame_skip=2)
        if not ok or frame is None:
            break
        tracks, _, warn = tracker.update(det, frame, f_idx, f_idx / 12.0, conf_threshold=0.30)
        assert warn is None
        for tr in tracks:
            max_hist_len = max(max_hist_len, len(tr.history))
    vm.release()

    assert tracker.unique_pedestrians_count >= 1
    assert max_hist_len >= 2
