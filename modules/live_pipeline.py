"""Thread-Safe Real-Time Camera Capture & AI Safety Pipeline for CrossCue.

Decouples frame capture from YOLO+ByteTrack inference and risk analysis so the
Streamlit UI remains responsive without freezing, frame queues never build up
lag, and camera resources are cleanly acquired and released across reruns.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import AppSettings, DEFAULT_CAMERA_INDEX, SUPPORTED_CAMERA_INDEXES
from modules.analytics import SessionMetrics
from modules.crossing_zone import CrossingZone
from modules.database import DatabaseManager
from modules.detection import DetectionSummary, YOLODetector
from modules.risk_analysis import ConflictRiskEngine, FrameRiskResult
from modules.tracking import ObjectTracker, TrackedObject
from modules.video_input import (
    CameraDeviceInfo,
    VideoInputManager,
    VideoMetadata,
    discover_cameras,
    resize_frame_for_inference,
    select_default_camera_index,
)
from modules.warning_system import VirtualWarningBeacon


@dataclass
class LiveMonitorConfig:
    """Thread-safe runtime knobs updated from Streamlit controls."""

    confidence_threshold: float = 0.35
    inference_size: int = 640
    frame_skip: int = 1
    show_trajectories: bool = True
    show_arrows: bool = True
    show_zone: bool = True
    allow_audio: bool = True
    mute_audio: bool = False
    auto_reconnect: bool = True
    max_reconnect_attempts: int = 5


@dataclass
class LiveMonitorSnapshot:
    """Immutable-by-convention UI snapshot produced by the real-time pipeline."""

    camera_status: str = "DISCONNECTED"  # DISCONNECTED, CONNECTED, MONITORING, RECONNECTING, COMPLETED, ERROR
    status_message: str = "Camera standby."
    is_camera_open: bool = False
    is_monitoring: bool = False
    source_name: str = "None"
    source_type: str = "none"
    source_resolution: str = "N/A"
    frame_idx: int = 0
    raw_frame_bgr: Optional[np.ndarray] = None
    annotated_frame_rgb: Optional[np.ndarray] = None
    det_summary: DetectionSummary = field(default_factory=DetectionSummary)
    tracks: List[TrackedObject] = field(default_factory=list)
    risk_result: Optional[FrameRiskResult] = None
    beacon_html: str = ""
    beacon_level: str = "LOW"
    beacon_active: bool = False
    beacon_activations: int = 0
    beacon_headline: str = "LOW RISK - NORMAL CONDITION"
    last_warning_timestamp: Optional[str] = None
    last_warning_message: str = "No warnings triggered in current session."
    capture_fps: float = 0.0
    processing_fps: float = 0.0
    inference_ms: float = 0.0
    latency_ms: float = 0.0
    frames_dropped: int = 0
    total_analyzed_frames: int = 0
    unique_pedestrians: int = 0
    unique_motorcycles: int = 0
    unique_vehicles: int = 0
    last_error: Optional[str] = None
    last_warning_msg: Optional[str] = None


class RealtimeSafetyMonitor:
    """Coordinates live camera/video capture, YOLO+ByteTrack, risk prediction, beacon & SQLite."""

    def __init__(
        self,
        detector: YOLODetector,
        tracker: ObjectTracker,
        crossing_zone: CrossingZone,
        risk_engine: ConflictRiskEngine,
        beacon: VirtualWarningBeacon,
        db: DatabaseManager,
        session_metrics: SessionMetrics,
        settings: AppSettings,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._crossing_zone = crossing_zone
        self._risk_engine = risk_engine
        self._beacon = beacon
        self._db = db
        self._metrics = session_metrics
        self._settings = settings

        self._video_manager = VideoInputManager()
        self._cap_lock = threading.RLock()
        self._pipeline_lock = threading.RLock()
        self._raw_cond = threading.Condition()
        self._snapshot_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None

        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_raw_seq: int = 0
        self._latest_raw_consumed_seq: int = 0
        self._latest_raw_frame_idx: int = 0
        self._latest_raw_ts: float = 0.0
        self._frames_dropped: int = 0
        self._capture_fps: float = 0.0
        self._processing_fps: float = 0.0

        self._runtime_cfg = LiveMonitorConfig(
            confidence_threshold=settings.confidence_threshold,
            inference_size=settings.inference_size,
            frame_skip=settings.frame_skip,
            mute_audio=settings.mute_audio,
            allow_audio=not settings.mute_audio,
        )

        self._snapshot = LiveMonitorSnapshot(
            beacon_html=self._beacon.render_html(),
            beacon_level=self._beacon.current_level,
            beacon_active=self._beacon.is_active,
            beacon_activations=self._beacon.total_activations,
            beacon_headline=self._beacon.state_info["headline"],
        )

    @property
    def video_manager(self) -> VideoInputManager:
        return self._video_manager

    @property
    def is_monitoring(self) -> bool:
        return (
            not self._stop_event.is_set()
            and self._inference_thread is not None
            and self._inference_thread.is_alive()
        )

    @property
    def is_camera_open(self) -> bool:
        with self._cap_lock:
            return self._video_manager.is_open

    @property
    def metadata(self) -> Optional[VideoMetadata]:
        with self._cap_lock:
            return self._video_manager.metadata

    def update_runtime_options(
        self,
        confidence_threshold: Optional[float] = None,
        inference_size: Optional[int] = None,
        frame_skip: Optional[int] = None,
        show_trajectories: Optional[bool] = None,
        show_arrows: Optional[bool] = None,
        show_zone: Optional[bool] = None,
        mute_audio: Optional[bool] = None,
    ) -> None:
        """Update live pipeline parameters safely while running."""
        with self._pipeline_lock:
            if confidence_threshold is not None:
                self._runtime_cfg.confidence_threshold = float(confidence_threshold)
                self._settings.confidence_threshold = float(confidence_threshold)
            if inference_size is not None:
                self._runtime_cfg.inference_size = int(inference_size)
                self._settings.inference_size = int(inference_size)
            if frame_skip is not None:
                self._runtime_cfg.frame_skip = max(1, int(frame_skip))
                self._settings.frame_skip = max(1, int(frame_skip))
            if show_trajectories is not None:
                self._runtime_cfg.show_trajectories = bool(show_trajectories)
            if show_arrows is not None:
                self._runtime_cfg.show_arrows = bool(show_arrows)
            if show_zone is not None:
                self._runtime_cfg.show_zone = bool(show_zone)
            if mute_audio is not None:
                self._runtime_cfg.mute_audio = bool(mute_audio)
                self._runtime_cfg.allow_audio = not bool(mute_audio)
                self._settings.mute_audio = bool(mute_audio)
                self._beacon.set_mute(bool(mute_audio))

    def _refresh_idle_snapshot(self, status: str, message: str, error: Optional[str] = None) -> None:
        with self._cap_lock:
            is_open = self._video_manager.is_open
            meta = self._video_manager.metadata
        with self._snapshot_lock:
            self._snapshot.camera_status = status
            self._snapshot.status_message = message
            self._snapshot.is_camera_open = is_open
            self._snapshot.is_monitoring = self.is_monitoring
            self._snapshot.last_error = error
            if meta is not None:
                self._snapshot.source_name = meta.source_name
                self._snapshot.source_type = meta.source_type
                self._snapshot.source_resolution = f"{meta.width}x{meta.height}"
            else:
                self._snapshot.source_name = "None"
                self._snapshot.source_type = "none"
                self._snapshot.source_resolution = "N/A"
            self._snapshot.beacon_html = self._beacon.render_html()
            self._snapshot.beacon_level = self._beacon.current_level
            self._snapshot.beacon_active = self._beacon.is_active
            self._snapshot.beacon_activations = self._beacon.total_activations
            self._snapshot.beacon_headline = self._beacon.state_info["headline"]
            latest_w = self._beacon.latest_warning
            self._snapshot.last_warning_timestamp = latest_w.timestamp_iso if latest_w else None
            self._snapshot.last_warning_message = (
                latest_w.reason if latest_w else self._beacon.state_info["subtext"]
            )

    def scan_cameras(self, preferred_index: Optional[int] = None) -> Tuple[List[CameraDeviceInfo], int]:
        """Scan camera indexes 0..3 safely without opening competing sessions on active hardware."""
        with self._cap_lock:
            devices = self._video_manager.discover_cameras(indexes=SUPPORTED_CAMERA_INDEXES)
        recommended_idx = select_default_camera_index(devices, preferred_index=preferred_index)
        return devices, recommended_idx

    def connect_webcam(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        width: int = 640,
        height: int = 480,
    ) -> Tuple[bool, str]:
        """Connect safely to a laptop webcam, preventing duplicate competing sessions."""
        self.stop_monitoring()
        with self._cap_lock:
            ok, msg = self._video_manager.open_webcam(
                camera_index=camera_index,
                target_width=width,
                target_height=height,
            )
            if ok:
                self._reset_pipeline_state(reset_metrics=True)
                self._refresh_idle_snapshot("CONNECTED", msg)
            else:
                self._refresh_idle_snapshot("ERROR", msg, error=msg)
            return ok, msg

    def connect_rtsp(self, rtsp_url: str) -> Tuple[bool, str]:
        """Connect safely to an optional IP camera RTSP/HTTP stream."""
        self.stop_monitoring()
        with self._cap_lock:
            ok, msg = self._video_manager.open_rtsp(rtsp_url)
            if ok:
                self._reset_pipeline_state(reset_metrics=True)
                self._refresh_idle_snapshot("CONNECTED", msg)
            else:
                self._refresh_idle_snapshot("ERROR", msg, error=msg)
            return ok, msg

    def connect_file(self, file_path: str | Path, display_name: Optional[str] = None) -> Tuple[bool, str]:
        """Open a recorded traffic video file safely."""
        self.stop_monitoring()
        with self._cap_lock:
            ok, msg = self._video_manager.open_file(file_path, display_name=display_name)
            if ok:
                self._reset_pipeline_state(reset_metrics=True)
                self._refresh_idle_snapshot("CONNECTED", msg)
            else:
                self._refresh_idle_snapshot("ERROR", msg, error=msg)
            return ok, msg

    def stop_camera(self) -> None:
        """Stop monitoring threads first and release underlying VideoCapture hardware."""
        self.stop_monitoring()
        with self._cap_lock:
            self._video_manager.release()
        self._refresh_idle_snapshot("DISCONNECTED", "Camera stopped and released.")

    def _reset_pipeline_state(self, reset_metrics: bool = True) -> None:
        with self._pipeline_lock:
            self._tracker.reset(self._detector)
            self._risk_engine.reset()
            self._beacon.reset()
            if reset_metrics:
                self._metrics.reset()
            self._latest_raw_frame = None
            self._latest_raw_seq = 0
            self._latest_raw_consumed_seq = 0
            self._latest_raw_frame_idx = 0
            self._frames_dropped = 0
            self._capture_fps = 0.0
            self._processing_fps = 0.0
        with self._snapshot_lock:
            self._snapshot.frame_idx = 0
            self._snapshot.raw_frame_bgr = None
            self._snapshot.annotated_frame_rgb = None
            self._snapshot.det_summary = DetectionSummary()
            self._snapshot.tracks = []
            self._snapshot.risk_result = None
            self._snapshot.capture_fps = 0.0
            self._snapshot.processing_fps = 0.0
            self._snapshot.inference_ms = 0.0
            self._snapshot.latency_ms = 0.0
            self._snapshot.frames_dropped = 0
            self._snapshot.last_error = None
            self._snapshot.last_warning_msg = None
            if reset_metrics:
                self._snapshot.total_analyzed_frames = 0
                self._snapshot.unique_pedestrians = 0
                self._snapshot.unique_motorcycles = 0
                self._snapshot.unique_vehicles = 0
            self._snapshot.beacon_html = self._beacon.render_html()
            self._snapshot.beacon_level = self._beacon.current_level
            self._snapshot.beacon_active = self._beacon.is_active
            self._snapshot.beacon_activations = self._beacon.total_activations
            self._snapshot.beacon_headline = self._beacon.state_info["headline"]
            latest_w = self._beacon.latest_warning
            self._snapshot.last_warning_timestamp = latest_w.timestamp_iso if latest_w else None
            self._snapshot.last_warning_message = (
                latest_w.reason if latest_w else self._beacon.state_info["subtext"]
            )

    def start_monitoring(self) -> Tuple[bool, str]:
        """Launch decoupled capture and inference threads for continuous monitoring."""
        if self.is_monitoring:
            return True, "Live monitoring is already running."

        if not self._detector.is_ready:
            err = self._detector.load_error or "YOLO detector is not ready."
            self._refresh_idle_snapshot("ERROR", err, error=err)
            return False, err

        with self._cap_lock:
            if not self._video_manager.is_open:
                err = "No camera or video source connected. Click 'Start Camera' or select a video first."
                self._refresh_idle_snapshot("DISCONNECTED", err, error=err)
                return False, err
            meta = self._video_manager.metadata
            if meta is not None and meta.source_type == "file" and meta.total_frames > 0:
                if self._video_manager.current_frame_index >= meta.total_frames - 1:
                    self._video_manager.seek_frame(0)

        self._stop_event.clear()
        self._refresh_idle_snapshot("MONITORING", "Real-time AI monitoring active.")

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="CrossCue-Capture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="CrossCue-Inference",
            daemon=True,
        )
        self._capture_thread.start()
        self._inference_thread.start()
        return True, "Real-time monitoring started."

    def stop_monitoring(self, release_live_camera: bool = True) -> None:
        """Stop monitoring threads gracefully and release live camera handles when requested."""
        self._stop_event.set()
        with self._raw_cond:
            self._raw_cond.notify_all()

        curr = threading.current_thread()
        for t in (self._inference_thread, self._capture_thread):
            if t is not None and t.is_alive() and t is not curr:
                t.join(timeout=3.0)

        self._capture_thread = None
        self._inference_thread = None

        released_live = False
        with self._cap_lock:
            is_open = self._video_manager.is_open
            meta = self._video_manager.metadata
            if release_live_camera and is_open and meta is not None and meta.source_type in ("webcam", "rtsp"):
                self._video_manager.release()
                is_open = False
                released_live = True

        if released_live:
            self._refresh_idle_snapshot("DISCONNECTED", "Monitoring stopped and camera released.")
        elif is_open:
            self._refresh_idle_snapshot("CONNECTED", "Monitoring paused. Source remains loaded.")
        else:
            self._refresh_idle_snapshot("DISCONNECTED", "Monitoring stopped.")

    def reset_monitoring(self) -> None:
        """Reset tracking IDs, risk smoothing, beacon, and session counters; rewind file if applicable."""
        was_running = self.is_monitoring
        if was_running:
            self.stop_monitoring()
        with self._cap_lock:
            if self._video_manager.is_open and self._video_manager.metadata is not None:
                if self._video_manager.metadata.source_type == "file":
                    self._video_manager.seek_frame(0)
        self._reset_pipeline_state(reset_metrics=True)
        if was_running:
            self.start_monitoring()
        else:
            with self._cap_lock:
                is_open = self._video_manager.is_open
            self._refresh_idle_snapshot(
                "CONNECTED" if is_open else "DISCONNECTED",
                "Monitoring state reset.",
            )

    def step_once(self) -> Tuple[bool, str]:
        """Process exactly one frame synchronously (useful for single-step inspection or tests)."""
        if not self._detector.is_ready:
            return False, self._detector.load_error or "YOLO detector unavailable."
        with self._cap_lock:
            if not self._video_manager.is_open:
                return False, "No camera or video source connected."
            meta = self._video_manager.metadata
            fps = meta.fps if meta else 25.0
            source_name = meta.source_name if meta else "stream"
            source_type = meta.source_type if meta else "unknown"
            res_str = f"{meta.width}x{meta.height}" if meta else "N/A"
            ok, frame_bgr, f_idx = self._video_manager.read_frame(frame_skip=self._runtime_cfg.frame_skip)

        if not ok or frame_bgr is None:
            return False, "End of stream or no frame received."

        ts_sec = f_idx / max(1.0, float(fps))
        self._process_and_publish(
            raw_frame_bgr=frame_bgr,
            frame_idx=f_idx,
            timestamp_sec=ts_sec,
            source_name=source_name,
            source_type=source_type,
            source_resolution=res_str,
            camera_status="CONNECTED",
            status_message=f"Processed frame #{f_idx}.",
        )
        return True, f"Processed frame #{f_idx}."

    def _capture_loop(self) -> None:
        """Continuously grab newest frame from camera/video, handling disconnects gracefully."""
        consecutive_failures = 0
        last_cap_ts = 0.0
        stream_start_wall = time.monotonic()

        while not self._stop_event.is_set():
            with self._cap_lock:
                if not self._video_manager.is_open or self._video_manager.metadata is None:
                    break
                meta = self._video_manager.metadata
                source_type = meta.source_type
                file_fps = meta.fps if meta.fps > 0 else 25.0
                ok, frame_bgr, f_idx = self._video_manager.read_frame(frame_skip=1)

            if ok and frame_bgr is not None:
                consecutive_failures = 0
                now = time.perf_counter()
                if last_cap_ts > 0:
                    dt = now - last_cap_ts
                    if dt > 0:
                        inst = 1.0 / dt
                        self._capture_fps = (
                            inst if self._capture_fps == 0 else 0.8 * self._capture_fps + 0.2 * inst
                        )
                last_cap_ts = now

                ts_sec = (
                    (time.monotonic() - stream_start_wall)
                    if source_type in ("webcam", "rtsp")
                    else (f_idx / max(1.0, file_fps))
                )

                with self._raw_cond:
                    # Single-slot bounded overwrite keeps latency minimal and prevents queue buildup
                    if self._latest_raw_frame is not None and self._latest_raw_seq > self._latest_raw_consumed_seq:
                        self._frames_dropped += 1
                    self._latest_raw_frame = frame_bgr
                    self._latest_raw_seq += 1
                    self._latest_raw_frame_idx = f_idx
                    self._latest_raw_ts = ts_sec
                    self._raw_cond.notify_all()

                # Pace recorded video files near native FPS so playback looks natural
                if source_type == "file":
                    time.sleep(min(0.06, 1.0 / max(10.0, file_fps)))
                else:
                    time.sleep(0.002)
                continue

            # Handle EOF for recorded files vs live stream disconnection
            if source_type == "file":
                self._stop_event.set()
                with self._raw_cond:
                    self._raw_cond.notify_all()
                with self._snapshot_lock:
                    self._snapshot.camera_status = "COMPLETED"
                    self._snapshot.status_message = (
                        f"Video playback completed ({self._metrics.total_analyzed_frames} frames analyzed)."
                    )
                    self._snapshot.is_monitoring = False
                break

            consecutive_failures += 1
            if consecutive_failures < 3:
                time.sleep(0.05)
                continue

            # Attempt graceful reconnection for live webcam / RTSP
            if not self._runtime_cfg.auto_reconnect:
                self._stop_event.set()
                self._refresh_idle_snapshot(
                    "DISCONNECTED",
                    "Live camera feed lost.",
                    error="Camera disconnected during live monitoring.",
                )
                break

            reconnected = False
            for attempt in range(1, self._runtime_cfg.max_reconnect_attempts + 1):
                if self._stop_event.is_set():
                    break
                with self._snapshot_lock:
                    self._snapshot.camera_status = "RECONNECTING"
                    self._snapshot.status_message = (
                        f"Camera signal lost. Reconnecting ({attempt}/{self._runtime_cfg.max_reconnect_attempts})..."
                    )
                with self._cap_lock:
                    rec_ok, rec_msg = self._video_manager.reconnect()
                if rec_ok:
                    reconnected = True
                    consecutive_failures = 0
                    with self._snapshot_lock:
                        self._snapshot.camera_status = "MONITORING"
                        self._snapshot.status_message = rec_msg
                        self._snapshot.last_error = None
                    break
                time.sleep(0.6)

            if not reconnected:
                self._stop_event.set()
                with self._raw_cond:
                    self._raw_cond.notify_all()
                with self._cap_lock:
                    self._video_manager.release()
                self._refresh_idle_snapshot(
                    "DISCONNECTED",
                    "Camera disconnected and automatic reconnection failed.",
                    error="Camera disconnected. Reconnect the device and click 'Start Camera'.",
                )
                break

    def _inference_loop(self) -> None:
        """Consume the newest captured frame, apply frame_skip, and run full AI safety pipeline."""
        last_seq = 0
        while not self._stop_event.is_set():
            with self._raw_cond:
                while not self._stop_event.is_set() and self._latest_raw_seq == last_seq:
                    self._raw_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    break
                if self._latest_raw_seq == last_seq or self._latest_raw_frame is None:
                    continue
                seq = self._latest_raw_seq
                self._latest_raw_consumed_seq = seq
                frame_bgr = self._latest_raw_frame
                f_idx = self._latest_raw_frame_idx
                ts_sec = self._latest_raw_ts

            last_seq = seq
            skip = max(1, int(self._runtime_cfg.frame_skip))
            if skip > 1 and (seq % skip) != 0:
                continue

            with self._cap_lock:
                meta = self._video_manager.metadata
                source_name = meta.source_name if meta else "Live Camera"
                source_type = meta.source_type if meta else "webcam"
                res_str = f"{meta.width}x{meta.height}" if meta else "N/A"

            self._process_and_publish(
                raw_frame_bgr=frame_bgr,
                frame_idx=f_idx,
                timestamp_sec=ts_sec,
                source_name=source_name,
                source_type=source_type,
                source_resolution=res_str,
                camera_status="MONITORING",
                status_message=f"Live AI monitoring active ({source_name})",
            )

    def _process_and_publish(
        self,
        raw_frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        source_name: str,
        source_type: str,
        source_resolution: str,
        camera_status: str,
        status_message: str,
    ) -> None:
        with self._pipeline_lock:
            cfg = self._runtime_cfg
            proc_frame, _ = resize_frame_for_inference(raw_frame_bgr, cfg.inference_size)
            t0 = time.perf_counter()

            tracks, det_summary, track_warn = self._tracker.update(
                detector=self._detector,
                frame=proc_frame,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
                conf_threshold=cfg.confidence_threshold,
                imgsz=cfg.inference_size,
            )
            inference_ms = (time.perf_counter() - t0) * 1000.0
            risk_result = self._risk_engine.analyze_frame(
                tracks=tracks,
                crossing_zone=self._crossing_zone,
                frame_shape=proc_frame.shape,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )
            beacon_record = self._beacon.update(risk_result, allow_audio=cfg.allow_audio)

            logged_by_level: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
            for ev in risk_result.loggable_events:
                if ev.risk_level not in ("MEDIUM", "HIGH"):
                    continue
                inserted_id = self._db.log_event(
                    video_source=source_name,
                    frame_idx=frame_idx,
                    video_time_sec=timestamp_sec,
                    pedestrian_track_id=ev.pedestrian_id,
                    vehicle_track_id=ev.vehicle_id,
                    vehicle_class=ev.vehicle_class,
                    risk_level=ev.risk_level,
                    risk_score=ev.smoothed_score,
                    estimated_ttc_sec=(ev.ttc_est_sec if ev.ttc_reliable else None),
                    estimated_pet_sec=ev.pet_est_sec,
                    conflict_location_norm=ev.conflict_point_norm,
                    conflict_location_px=ev.conflict_point_px,
                    warning_activated=(beacon_record is not None or self._beacon.is_active),
                    explanation=ev.explanation,
                )
                if inserted_id is not None:
                    logged_by_level[ev.risk_level] = logged_by_level.get(ev.risk_level, 0) + 1

            self._metrics.record_frame(
                det_summary=det_summary,
                risk_result=risk_result,
                unique_pedestrians=self._tracker.unique_pedestrians_count,
                unique_motorcycles=self._tracker.unique_motorcycles_count,
                unique_vehicles=self._tracker.unique_vehicles_count,
                warning_activated_count=self._beacon.total_activations,
                logged_events_count_by_level=logged_by_level,
            )

            annotated = proc_frame.copy()
            if cfg.show_zone:
                annotated = self._crossing_zone.draw_overlay(
                    annotated,
                    risk_level=risk_result.overall_risk_level,
                    pedestrians_in_zone=risk_result.pedestrians_in_zone,
                    vehicles_approaching=risk_result.vehicles_approaching_zone,
                )
            annotated = self._tracker.draw_tracks(
                annotated,
                tracks,
                show_trajectories=cfg.show_trajectories,
                show_velocity_arrows=cfg.show_arrows,
            )
            annotated = self._risk_engine.draw_conflict_overlays(annotated, risk_result, tracks)
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(1.0, elapsed_ms)
            self._processing_fps = (
                inst_fps if self._processing_fps == 0 else 0.75 * self._processing_fps + 0.25 * inst_fps
            )

            beacon_html = self._beacon.render_html()
            beacon_level = self._beacon.current_level
            beacon_active = self._beacon.is_active
            beacon_activations = self._beacon.total_activations
            beacon_headline = self._beacon.state_info["headline"]
            latest_w = self._beacon.latest_warning
            last_w_ts = latest_w.timestamp_iso if latest_w else None
            last_w_msg = latest_w.reason if latest_w else self._beacon.state_info["subtext"]
            total_frames = self._metrics.total_analyzed_frames
            u_ped = self._tracker.unique_pedestrians_count
            u_moto = self._tracker.unique_motorcycles_count
            u_veh = self._tracker.unique_vehicles_count

        with self._snapshot_lock:
            self._snapshot = LiveMonitorSnapshot(
                camera_status=camera_status if not self._stop_event.is_set() else self._snapshot.camera_status,
                status_message=status_message,
                is_camera_open=self.is_camera_open,
                is_monitoring=self.is_monitoring,
                source_name=source_name,
                source_type=source_type,
                source_resolution=source_resolution,
                frame_idx=frame_idx,
                raw_frame_bgr=proc_frame,
                annotated_frame_rgb=annotated_rgb,
                det_summary=det_summary,
                tracks=list(tracks),
                risk_result=risk_result,
                beacon_html=beacon_html,
                beacon_level=beacon_level,
                beacon_active=beacon_active,
                beacon_activations=beacon_activations,
                beacon_headline=beacon_headline,
                last_warning_timestamp=last_w_ts,
                last_warning_message=last_w_msg,
                capture_fps=self._capture_fps,
                processing_fps=self._processing_fps,
                inference_ms=inference_ms,
                latency_ms=elapsed_ms,
                frames_dropped=self._frames_dropped,
                total_analyzed_frames=total_frames,
                unique_pedestrians=u_ped,
                unique_motorcycles=u_moto,
                unique_vehicles=u_veh,
                last_error=None,
                last_warning_msg=track_warn,
            )

    def get_snapshot(self) -> LiveMonitorSnapshot:
        """Return a thread-safe snapshot of the current live state."""
        with self._snapshot_lock:
            return self._snapshot
