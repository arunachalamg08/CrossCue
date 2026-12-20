"""Object Tracking Module for CrossCue.

Implements persistent multi-object tracking using ByteTrack:
- Uses Ultralytics' built-in ByteTrack interface (`model.track(..., tracker="bytetrack.yaml")`)
  when running the PyTorch/Ultralytics backend.
- Uses an authentic NumPy + SciPy ByteTrack engine (8-state Kalman Filter +
  two-stage high/low-confidence IoU matching via `scipy.optimize.linear_sum_assignment`)
  when running the ONNX Runtime backend or when `lap` is unavailable.

Maintains persistent tracking IDs, short trajectory histories, image-space
velocities, movement directions, and graceful occlusion handling.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from config import (
    BGR_COLORS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_INFERENCE_SIZE,
    TARGET_CLASSES,
)
from modules.detection import Detection, DetectionSummary, YOLODetector, classify_role, summarize_detections


@dataclass
class TrackPoint:
    """Single historical point on a tracked object's trajectory."""

    frame_idx: int
    timestamp_sec: float
    cx_px: float
    cy_px: float
    foot_x_px: float
    foot_y_px: float
    norm_cx: float
    norm_cy: float
    norm_foot_x: float
    norm_foot_y: float


@dataclass
class TrackedObject:
    """Persistent tracked state for a pedestrian or vehicle."""

    track_id: int
    class_id: int
    class_name: str
    category: str
    is_motorized: bool
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    center_px: Tuple[float, float]
    foot_px: Tuple[float, float]
    norm_center: Tuple[float, float]
    norm_foot: Tuple[float, float]
    velocity_norm: Tuple[float, float] = (0.0, 0.0)  # normalized units / sec
    velocity_px: Tuple[float, float] = (0.0, 0.0)    # pixels / sec
    speed_norm: float = 0.0
    direction_deg: Optional[float] = None
    direction_label: str = "Stationary"
    history: Deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=30))
    last_seen_frame: int = 0
    last_seen_ts: float = 0.0
    frames_missing: int = 0
    is_active: bool = True


def _direction_label_from_vector(
    vx: float, vy: float, speed: float, min_speed: float = 0.012
) -> Tuple[Optional[float], str]:
    """Convert image-space velocity vector into angle (deg) and readable direction label."""
    if speed < min_speed:
        return None, "Stationary"
    angle = float(np.degrees(np.arctan2(vy, vx))) % 360.0
    if 337.5 <= angle or angle < 22.5:
        label = "Right"
    elif 22.5 <= angle < 67.5:
        label = "Down-Right"
    elif 67.5 <= angle < 112.5:
        label = "Down"
    elif 112.5 <= angle < 157.5:
        label = "Down-Left"
    elif 157.5 <= angle < 202.5:
        label = "Left"
    elif 202.5 <= angle < 247.5:
        label = "Up-Left"
    elif 247.5 <= angle < 292.5:
        label = "Up"
    else:
        label = "Up-Right"
    return angle, label


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between [N, 4] and [M, 4] xyxy bounding boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0][None, :], boxes_b[:, 1][None, :], boxes_b[:, 2][None, :], boxes_b[:, 3][None, :]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter_area + 1e-6
    return inter_area / union


class _KalmanBoxTracklet:
    """Constant-velocity 8-state Kalman filter for ByteTrack [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self, track_id: int, det: Detection, frame_idx: int) -> None:
        self.track_id = track_id
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.category = det.category
        self.is_motorized = det.is_motorized
        self.confidence = det.confidence
        self.bbox_xyxy = det.bbox_xyxy
        self.last_frame = frame_idx
        self.age = 1
        self.lost_frames = 0
        self.state_name = "tracked"  # "tracked" or "lost"

        z = self._xyxy_to_z(det.bbox_xyxy)
        self.x = np.zeros((8, 1), dtype=np.float64)
        self.x[:4, 0] = z
        self.P = np.diag([10, 10, 1, 10, 25, 25, 1, 25]).astype(np.float64)
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.Q = np.diag([1.0, 1.0, 0.05, 1.0, 4.0, 4.0, 0.02, 4.0]).astype(np.float64)
        self.R = np.diag([2.0, 2.0, 0.05, 2.0]).astype(np.float64)

    @staticmethod
    def _xyxy_to_z(bbox: Tuple[float, float, float, float]) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = x1 + 0.5 * w
        cy = y1 + 0.5 * h
        return np.array([cx, cy, w / h, h], dtype=np.float64)

    def predicted_xyxy(self) -> Tuple[float, float, float, float]:
        cx, cy, a, h = self.x[:4, 0]
        h = max(2.0, float(h))
        w = max(2.0, float(a * h))
        return (float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h))

    def predict(self) -> None:
        if (self.x[3, 0] + self.x[7, 0]) <= 0:
            self.x[7, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1

    def update(self, det: Detection, frame_idx: int) -> None:
        z = self._xyxy_to_z(det.bbox_xyxy).reshape(4, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.class_id = det.class_id
        self.class_name = det.class_name
        self.category = det.category
        self.is_motorized = det.is_motorized
        self.confidence = det.confidence
        self.bbox_xyxy = det.bbox_xyxy
        self.last_frame = frame_idx
        self.lost_frames = 0
        self.state_name = "tracked"


class SciPyByteTrack:
    """Pure Python/NumPy/SciPy ByteTrack tracker (two-stage confidence + Kalman IoU association)."""

    def __init__(
        self,
        high_thresh: float = 0.35,
        low_thresh: float = 0.15,
        match_iou_thresh: float = 0.20,
        second_iou_thresh: float = 0.35,
        track_buffer: int = 20,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_thresh = match_iou_thresh
        self.second_iou_thresh = second_iou_thresh
        self.track_buffer = max(1, int(track_buffer))
        self.tracklets: Dict[int, _KalmanBoxTracklet] = {}
        self._next_id = 1

    def reset(self) -> None:
        self.tracklets.clear()
        self._next_id = 1

    def _associate(
        self,
        pool: List[_KalmanBoxTracklet],
        dets: List[Detection],
        min_iou: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not pool or not dets:
            return [], list(range(len(pool))), list(range(len(dets)))

        trk_boxes = np.array([t.predicted_xyxy() for t in pool], dtype=np.float32)
        det_boxes = np.array([d.bbox_xyxy for d in dets], dtype=np.float32)
        ious = _iou_matrix(trk_boxes, det_boxes)

        # Enforce same road-user category/class consistency so pedestrians don't merge with vehicles
        cost = 1.0 - ious
        for i, tr in enumerate(pool):
            for j, dt in enumerate(dets):
                if tr.category != dt.category:
                    cost[i, j] = 1e6

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_t = set()
        matched_d = set()
        matches: List[Tuple[int, int]] = []

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] > 1e5:
                continue
            if ious[r, c] >= min_iou:
                matches.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(pool)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, detections: List[Detection], frame_idx: int) -> List[Tuple[int, Detection]]:
        """Update tracklets with new detections and return [(track_id, Detection)]."""
        for tr in self.tracklets.values():
            tr.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        active_pool = list(self.tracklets.values())
        matches1, unm_t1, unm_d1 = self._associate(active_pool, high_dets, self.match_iou_thresh)

        output: List[Tuple[int, Detection]] = []
        for t_idx, d_idx in matches1:
            tr = active_pool[t_idx]
            det = high_dets[d_idx]
            tr.update(det, frame_idx)
            output.append((tr.track_id, det))

        # Stage 2: associate remaining tracked objects with low-confidence detections
        rem_tracked = [active_pool[i] for i in unm_t1 if active_pool[i].state_name == "tracked"]
        matches2, unm_t2, _ = self._associate(rem_tracked, low_dets, self.second_iou_thresh)
        matched_rem_ids = set()
        for t_idx, d_idx in matches2:
            tr = rem_tracked[t_idx]
            det = low_dets[d_idx]
            tr.update(det, frame_idx)
            matched_rem_ids.add(tr.track_id)
            output.append((tr.track_id, det))

        # Mark unmatched tracklets as lost and prune expired ones
        matched_stage1_ids = {active_pool[t_idx].track_id for t_idx, _ in matches1}
        to_delete = []
        for tr in active_pool:
            if tr.track_id not in matched_stage1_ids and tr.track_id not in matched_rem_ids:
                tr.state_name = "lost"
                tr.lost_frames += 1
                if tr.lost_frames > self.track_buffer:
                    to_delete.append(tr.track_id)
        for tid in to_delete:
            del self.tracklets[tid]

        # Spawn new tracks for unmatched high-confidence detections
        for d_idx in unm_d1:
            det = high_dets[d_idx]
            tid = self._next_id
            self._next_id += 1
            self.tracklets[tid] = _KalmanBoxTracklet(tid, det, frame_idx)
            output.append((tid, det))

        return output


class ObjectTracker:
    """Tracks detections across frames using Ultralytics ByteTrack or SciPy ByteTrack."""

    def __init__(self, history_len: int = 30, max_missing_frames: int = 12) -> None:
        self.history_len = max(5, int(history_len))
        self.max_missing_frames = max(1, int(max_missing_frames))
        self.tracks: Dict[int, TrackedObject] = {}
        self.unique_ids_by_class: Dict[str, set] = {name: set() for name in TARGET_CLASSES.values()}
        self._scipy_bytetrack = SciPyByteTrack(track_buffer=max(15, self.max_missing_frames))
        self._fallback_next_id = 10000
        self.active_tracker_engine: str = "ByteTrack"

    def reset(self, detector: Optional[YOLODetector] = None) -> None:
        """Clear all track histories and reset the underlying ByteTrack state."""
        self.tracks.clear()
        self.unique_ids_by_class = {name: set() for name in TARGET_CLASSES.values()}
        self._scipy_bytetrack.reset()
        self._fallback_next_id = 10000
        if detector is not None:
            detector.reset_tracker_state()

    def update(
        self,
        detector: YOLODetector,
        frame: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
    ) -> Tuple[List[TrackedObject], DetectionSummary, Optional[str]]:
        """Run YOLO + ByteTrack on a frame and update trajectory histories."""
        if not detector.is_ready:
            return [], DetectionSummary(), detector.load_error or "YOLO detector is not initialized."
        if frame is None or frame.size == 0:
            return [], DetectionSummary(), "Empty video frame."

        h, w = frame.shape[:2]
        warning_msg: Optional[str] = None
        tracked_pairs: List[Tuple[int, Detection]] = []

        if detector.backend == "ultralytics":
            try:
                target_ids = sorted(TARGET_CLASSES.keys())
                results = detector.model.track(
                    source=frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=float(conf_threshold),
                    imgsz=int(imgsz),
                    classes=target_ids,
                    device=detector.device,
                    verbose=False,
                )
                self.active_tracker_engine = "Ultralytics ByteTrack"
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    conf_arr = boxes.conf.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    id_arr = (
                        boxes.id.cpu().numpy().astype(int)
                        if boxes.id is not None
                        else np.array([-1] * len(xyxy_arr), dtype=int)
                    )
                    for xyxy, conf, cls_id, tid in zip(xyxy_arr, conf_arr, cls_arr, id_arr):
                        if cls_id not in TARGET_CLASSES:
                            continue
                        if tid < 0:
                            tid = self._fallback_next_id
                            self._fallback_next_id += 1
                        x1, y1, x2, y2 = [float(v) for v in xyxy]
                        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                        category, is_motorized = classify_role(int(cls_id))
                        tracked_pairs.append(
                            (
                                int(tid),
                                Detection(
                                    class_id=int(cls_id),
                                    class_name=TARGET_CLASSES[int(cls_id)],
                                    category=category,
                                    is_motorized=is_motorized,
                                    confidence=float(conf),
                                    bbox_xyxy=(x1, y1, x2, y2),
                                    center_xy=(cx, cy),
                                    foot_xy=(cx, y2),
                                ),
                            )
                        )
            except Exception as exc:
                warning_msg = f"Ultralytics ByteTrack fallback active ({exc})."
                self._scipy_bytetrack.high_thresh = max(0.20, float(conf_threshold))
                self._scipy_bytetrack.low_thresh = max(0.10, float(conf_threshold) * 0.5)
                detections, _ = detector.detect(frame, conf_threshold=max(0.12, conf_threshold * 0.6), imgsz=imgsz)
                tracked_pairs = self._scipy_bytetrack.update(detections, frame_idx)
                self.active_tracker_engine = "ByteTrack (SciPy Kalman-IoU)"
        else:
            # ONNX Runtime backend + ByteTrack (two-stage confidence association + Kalman Filter)
            self.active_tracker_engine = "ByteTrack (SciPy Kalman-IoU)"
            self._scipy_bytetrack.high_thresh = max(0.15, float(conf_threshold))
            self._scipy_bytetrack.low_thresh = max(0.10, float(conf_threshold) * 0.5)
            detections, _ = detector.detect(
                frame,
                conf_threshold=self._scipy_bytetrack.low_thresh,
                imgsz=imgsz,
            )
            tracked_pairs = self._scipy_bytetrack.update(detections, frame_idx)

        seen_ids = set()
        current_detections: List[Detection] = []

        for tid, det in tracked_pairs:
            current_detections.append(det)
            seen_ids.add(tid)
            self.unique_ids_by_class[det.class_name].add(tid)

            x1, y1, x2, y2 = det.bbox_xyxy
            cx, cy = det.center_xy
            fx, fy = det.foot_xy
            norm_cx = cx / max(1.0, float(w))
            norm_cy = cy / max(1.0, float(h))
            norm_fx = fx / max(1.0, float(w))
            norm_fy = fy / max(1.0, float(h))

            point = TrackPoint(
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                cx_px=cx,
                cy_px=cy,
                foot_x_px=fx,
                foot_y_px=fy,
                norm_cx=norm_cx,
                norm_cy=norm_cy,
                norm_foot_x=norm_fx,
                norm_foot_y=norm_fy,
            )

            if tid not in self.tracks:
                hist: Deque[TrackPoint] = deque(maxlen=self.history_len)
                hist.append(point)
                self.tracks[tid] = TrackedObject(
                    track_id=tid,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    category=det.category,
                    is_motorized=det.is_motorized,
                    confidence=det.confidence,
                    bbox_xyxy=(x1, y1, x2, y2),
                    center_px=(cx, cy),
                    foot_px=(fx, fy),
                    norm_center=(norm_cx, norm_cy),
                    norm_foot=(norm_fx, norm_fy),
                    history=hist,
                    last_seen_frame=frame_idx,
                    last_seen_ts=timestamp_sec,
                    frames_missing=0,
                    is_active=True,
                )
            else:
                tr = self.tracks[tid]
                tr.class_id = det.class_id
                tr.class_name = det.class_name
                tr.category = det.category
                tr.is_motorized = det.is_motorized
                tr.confidence = det.confidence
                tr.bbox_xyxy = (x1, y1, x2, y2)
                tr.center_px = (cx, cy)
                tr.foot_px = (fx, fy)
                tr.norm_center = (norm_cx, norm_cy)
                tr.norm_foot = (norm_fx, norm_fy)
                tr.history.append(point)
                tr.last_seen_frame = frame_idx
                tr.last_seen_ts = timestamp_sec
                tr.frames_missing = 0
                tr.is_active = True
                self._update_kinematics(tr)

        # Handle temporary detection disappearance gracefully
        stale_ids: List[int] = []
        for tid, tr in self.tracks.items():
            if tid not in seen_ids:
                tr.is_active = False
                tr.frames_missing += 1
                if tr.frames_missing > self.max_missing_frames:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self.tracks[tid]

        active_tracks = [tr for tr in self.tracks.values() if tr.is_active]
        return active_tracks, summarize_detections(current_detections), warning_msg

    @staticmethod
    def _update_kinematics(track: TrackedObject) -> None:
        """Estimate smoothed image-space velocity and direction from recent trajectory."""
        if len(track.history) < 2:
            track.velocity_norm = (0.0, 0.0)
            track.velocity_px = (0.0, 0.0)
            track.speed_norm = 0.0
            track.direction_deg = None
            track.direction_label = "Stationary"
            return

        pts = list(track.history)[-6:]
        p_start = pts[0]
        p_end = pts[-1]
        dt = p_end.timestamp_sec - p_start.timestamp_sec
        if dt <= 1e-4:
            dt = max(1, p_end.frame_idx - p_start.frame_idx) / 25.0

        vx_norm = (p_end.norm_foot_x - p_start.norm_foot_x) / dt
        vy_norm = (p_end.norm_foot_y - p_start.norm_foot_y) / dt
        vx_px = (p_end.foot_x_px - p_start.foot_x_px) / dt
        vy_px = (p_end.foot_y_px - p_start.foot_y_px) / dt
        speed_norm = float(np.hypot(vx_norm, vy_norm))
        angle, label = _direction_label_from_vector(vx_norm, vy_norm, speed_norm)

        track.velocity_norm = (float(vx_norm), float(vy_norm))
        track.velocity_px = (float(vx_px), float(vy_px))
        track.speed_norm = speed_norm
        track.direction_deg = angle
        track.direction_label = label

    @property
    def unique_pedestrians_count(self) -> int:
        return len(self.unique_ids_by_class.get("person", set()))

    @property
    def unique_motorcycles_count(self) -> int:
        return len(self.unique_ids_by_class.get("motorcycle", set()))

    @property
    def unique_vehicles_count(self) -> int:
        total = 0
        for cls_name in ("bicycle", "car", "motorcycle", "bus", "truck"):
            total += len(self.unique_ids_by_class.get(cls_name, set()))
        return total

    def draw_tracks(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        show_trajectories: bool = True,
        show_velocity_arrows: bool = True,
    ) -> np.ndarray:
        """Render bounding boxes, tracking IDs, center points, movement trails, and velocity arrows."""
        annotated = frame.copy()
        for tr in tracks:
            x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox_xyxy]
            cx, cy = int(round(tr.center_px[0])), int(round(tr.center_px[1]))
            color = BGR_COLORS.get(tr.class_name, (200, 200, 200))

            if show_trajectories and len(tr.history) >= 2:
                pts = np.array(
                    [[int(round(p.cx_px)), int(round(p.cy_px))] for p in tr.history],
                    dtype=np.int32,
                )
                cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)
            cv2.circle(annotated, (cx, cy), 5, (10, 17, 32), 1)
            label = f"ID {tr.track_id} | {tr.class_name} {tr.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(annotated, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 3, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (10, 17, 32),
                1,
                cv2.LINE_AA,
            )

            if show_velocity_arrows and tr.speed_norm >= 0.015:
                fx, fy = int(round(tr.foot_px[0])), int(round(tr.foot_px[1]))
                end_x = int(round(fx + np.clip(tr.velocity_px[0] * 0.6, -70, 70)))
                end_y = int(round(fy + np.clip(tr.velocity_px[1] * 0.6, -70, 70)))
                cv2.arrowedLine(annotated, (fx, fy), (end_x, end_y), color, 2, tipLength=0.3)

        return annotated
