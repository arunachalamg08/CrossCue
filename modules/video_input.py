"""Video and Camera Input Module for CrossCue.

Provides:
- `CameraManager`: reusable, thread-safe OpenCV `VideoCapture` manager for USB
  and built-in webcams (camera discovery across indexes 0..3, DirectShow on
  Windows, configurable resolution 640x480 / 1280x720 / 1920x1080, duplicate
  instance prevention, connection status monitoring, and clean release).
- `VideoInputManager`: unified input wrapper supporting `CameraManager` webcams,
  IP camera RTSP streams, uploaded MP4/AVI/MOV files, and sample videos.
"""

from __future__ import annotations

import platform
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import SUPPORTED_CAMERA_INDEXES, SUPPORTED_VIDEO_EXTENSIONS


@dataclass
class VideoMetadata:
    """Metadata describing the currently opened video, webcam, or RTSP stream."""

    source_name: str
    source_type: str  # "file", "webcam", or "rtsp"
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


@dataclass
class CameraDeviceInfo:
    """Real availability status for one OpenCV camera index (0..3)."""

    index: int
    label: str
    is_available: bool
    in_use: bool = False
    resolution: str = "N/A"
    status_text: str = "Unavailable"


@dataclass
class CameraStatus:
    """Connection health snapshot reported by CameraManager."""

    connected: bool
    camera_index: Optional[int]
    width: int
    height: int
    fps: float
    frames_read: int
    status_message: str
    last_error: Optional[str] = None


def validate_video_extension(filename: str) -> Tuple[bool, str]:
    """Validate whether a filename uses a supported video container format."""
    if not filename:
        return False, "No filename provided."
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        return False, f"Unsupported video format '{ext}'. Supported formats: {supported}."
    return True, ""


def validate_rtsp_url(rtsp_url: str) -> Tuple[bool, str]:
    """Validate basic IP camera stream URL syntax."""
    url = (rtsp_url or "").strip()
    if not url:
        return False, "Please enter an RTSP or HTTP stream URL."
    lower = url.lower()
    if not (
        lower.startswith("rtsp://")
        or lower.startswith("rtsps://")
        or lower.startswith("http://")
        or lower.startswith("https://")
    ):
        return False, "Invalid stream URL. Expected 'rtsp://...', 'rtsps://...', or 'http(s)://...'."
    return True, ""


def save_uploaded_video(uploaded_file) -> Tuple[Optional[Path], Optional[str]]:
    """Persist a Streamlit UploadedFile to a temporary file for OpenCV reading."""
    if uploaded_file is None:
        return None, "No video file uploaded."

    ok, err = validate_video_extension(uploaded_file.name)
    if not ok:
        return None, err

    suffix = Path(uploaded_file.name).suffix.lower()
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="crosscue_")
        tmp.write(uploaded_file.getbuffer())
        tmp.flush()
        tmp.close()
        return Path(tmp.name), None
    except Exception as exc:
        return None, f"Failed to buffer uploaded video: {exc}"


def resize_frame_for_inference(
    frame: np.ndarray, target_width: int
) -> Tuple[np.ndarray, float]:
    """Resize a BGR frame proportionally to target_width if wider than target_width."""
    if frame is None or frame.size == 0:
        return frame, 1.0

    h, w = frame.shape[:2]
    if target_width <= 0 or w <= target_width:
        return frame, 1.0

    scale = target_width / float(w)
    new_w = int(round(w * scale))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _open_webcam_capture(camera_index: int) -> cv2.VideoCapture:
    """Open local camera using DirectShow on Windows where appropriate, else default backend."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


def check_webcam_available(camera_index: int = 0) -> Tuple[bool, str]:
    """Probe whether a local camera index can be opened and deliver a frame."""
    if int(camera_index) < 0:
        return False, f"Invalid camera index {camera_index}. Must be >= 0."
    cap = _open_webcam_capture(int(camera_index))
    if not cap.isOpened():
        cap.release()
        return False, f"Camera index {camera_index} is unavailable or blocked."
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return False, f"Camera index {camera_index} opened but delivered no frames."
    return True, f"Camera index {camera_index} is available."


class CameraManager:
    """Thread-safe, reusable OpenCV camera manager preventing duplicate camera sessions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: Optional[int] = None
        self._width: int = 0
        self._height: int = 0
        self._fps: float = 0.0
        self._frames_read: int = 0
        self._connected: bool = False
        self._last_error: Optional[str] = None
        self._status_message: str = "Camera disconnected."

    def discover_cameras(
        self, indexes: Sequence[int] = SUPPORTED_CAMERA_INDEXES
    ) -> List[CameraDeviceInfo]:
        """Test camera indexes (0, 1, 2, 3) by opening and reading real frames.

        Skips re-opening the currently active index to prevent competing handles.
        Never fabricates camera availability.
        """
        devices: List[CameraDeviceInfo] = []
        with self._lock:
            active_idx = self._camera_index if self.is_connected() else None
            active_res = f"{self._width}x{self._height}" if active_idx is not None else "Active"

            for idx in indexes:
                idx_int = int(idx)
                label = f"Camera #{idx_int}"
                if idx_int < 0:
                    devices.append(
                        CameraDeviceInfo(
                            index=idx_int,
                            label=label,
                            is_available=False,
                            status_text="Invalid Index",
                        )
                    )
                    continue

                if active_idx is not None and idx_int == active_idx:
                    devices.append(
                        CameraDeviceInfo(
                            index=idx_int,
                            label=label,
                            is_available=True,
                            in_use=True,
                            resolution=active_res,
                            status_text="Available (Active)",
                        )
                    )
                    continue

                cap = _open_webcam_capture(idx_int)
                if not cap.isOpened():
                    cap.release()
                    devices.append(
                        CameraDeviceInfo(
                            index=idx_int,
                            label=label,
                            is_available=False,
                            in_use=False,
                            resolution="N/A",
                            status_text="Unavailable",
                        )
                    )
                    continue

                ret, frame = cap.read()
                if ret and frame is not None:
                    fh, fw = frame.shape[:2]
                    devices.append(
                        CameraDeviceInfo(
                            index=idx_int,
                            label=label,
                            is_available=True,
                            in_use=False,
                            resolution=f"{fw}x{fh}",
                            status_text="Available",
                        )
                    )
                else:
                    devices.append(
                        CameraDeviceInfo(
                            index=idx_int,
                            label=label,
                            is_available=False,
                            in_use=False,
                            resolution="N/A",
                            status_text="No Frames",
                        )
                    )
                cap.release()
        return devices

    def open_camera(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
    ) -> Tuple[bool, str]:
        """Open a camera cleanly at the requested resolution, closing any prior instance first."""
        with self._lock:
            idx = int(camera_index)
            if idx < 0 or idx not in SUPPORTED_CAMERA_INDEXES:
                supported_str = ", ".join(str(i) for i in SUPPORTED_CAMERA_INDEXES)
                msg = (
                    f"Camera #{idx} is unavailable or out of range. "
                    f"Supported camera indexes: {supported_str}."
                )
                self._last_error = msg
                self._status_message = msg
                self._connected = False
                return False, msg

            # Prevent duplicate camera instances
            self.close_camera()

            cap = _open_webcam_capture(idx)
            if not cap.isOpened():
                cap.release()
                msg = (
                    f"Camera #{idx} is unavailable or cannot be opened. Verify the USB/built-in camera "
                    "is connected and not in use by another application."
                )
                self._last_error = msg
                self._status_message = msg
                self._connected = False
                return False, msg

            if width > 0 and height > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                cap.release()
                msg = f"Camera #{idx} opened but failed to deliver frames."
                self._last_error = msg
                self._status_message = msg
                self._connected = False
                return False, msg

            actual_h, actual_w = test_frame.shape[:2]
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0 or fps > 120:
                fps = 25.0

            self._cap = cap
            self._camera_index = idx
            self._width = actual_w
            self._height = actual_h
            self._fps = fps
            self._frames_read = 0
            self._connected = True
            self._last_error = None
            self._status_message = f"Connected to Camera #{idx} ({actual_w}x{actual_h})."
            return True, self._status_message

    def read_frame(self, frame_skip: int = 1) -> Tuple[bool, Optional[np.ndarray], int]:
        """Read the next frame safely from the active camera."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                self._connected = False
                self._last_error = "Camera is not connected."
                self._status_message = self._last_error
                return False, None, self._frames_read

            skip = max(1, int(frame_skip))
            frame = None
            ret = False
            for _ in range(skip):
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    self._connected = False
                    self._last_error = f"Camera #{self._camera_index} failed to deliver frame."
                    self._status_message = "Camera signal lost."
                    return False, None, self._frames_read
                self._frames_read += 1

            self._connected = True
            self._last_error = None
            return True, frame, self._frames_read

    def is_connected(self) -> bool:
        """Return True only when a VideoCapture handle is open and healthy."""
        with self._lock:
            return bool(self._connected and self._cap is not None and self._cap.isOpened())

    def has_open_handle(self) -> bool:
        """Return True if an underlying VideoCapture handle exists and is open."""
        with self._lock:
            return bool(self._cap is not None and self._cap.isOpened())

    def get_status(self) -> CameraStatus:
        """Return current connection status metadata."""
        with self._lock:
            return CameraStatus(
                connected=self.is_connected(),
                camera_index=self._camera_index,
                width=self._width,
                height=self._height,
                fps=self._fps,
                frames_read=self._frames_read,
                status_message=self._status_message,
                last_error=self._last_error,
            )

    def close_camera(self) -> None:
        """Release VideoCapture resources safely and reset camera connection state."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
            self._cap = None
            self._camera_index = None
            self._width = 0
            self._height = 0
            self._fps = 0.0
            self._frames_read = 0
            self._connected = False
            self._status_message = "Camera closed and released."


def discover_cameras(
    indexes: Sequence[int] = SUPPORTED_CAMERA_INDEXES,
    active_index: Optional[int] = None,
    active_resolution: Optional[str] = None,
    camera_manager: Optional[CameraManager] = None,
) -> List[CameraDeviceInfo]:
    """Discover real camera availability across indexes 0..3."""
    if camera_manager is not None:
        return camera_manager.discover_cameras(indexes=indexes)

    tmp_mgr = CameraManager()
    if active_index is not None:
        # Preserve active index slot without opening a second handle
        devices: List[CameraDeviceInfo] = []
        for idx in indexes:
            idx_int = int(idx)
            if idx_int == int(active_index):
                devices.append(
                    CameraDeviceInfo(
                        index=idx_int,
                        label=f"Camera #{idx_int}",
                        is_available=True,
                        in_use=True,
                        resolution=active_resolution or "Active",
                        status_text="Available (Active)",
                    )
                )
            else:
                devices.extend(tmp_mgr.discover_cameras(indexes=(idx_int,)))
        return devices
    return tmp_mgr.discover_cameras(indexes=indexes)


def select_default_camera_index(
    devices: Sequence[CameraDeviceInfo],
    preferred_index: Optional[int] = None,
) -> int:
    """Pick preferred_index if available, else the first available camera (preferring non-zero if multiple)."""
    avail = [d for d in devices if d.is_available]
    if not avail:
        return 0
    if preferred_index is not None:
        for d in avail:
            if d.index == int(preferred_index):
                return d.index
    # If multiple cameras are connected, prefer secondary/external candidate without assuming index 1
    non_zero = [d.index for d in avail if d.index != 0]
    if non_zero:
        return non_zero[0]
    return avail[0].index


class VideoInputManager:
    """Unified manager for CameraManager webcams, RTSP IP streams, and recorded video files."""

    def __init__(self) -> None:
        self._camera_mgr = CameraManager()
        self._cap: Optional[cv2.VideoCapture] = None
        self._metadata: Optional[VideoMetadata] = None
        self._frame_index: int = 0
        self._last_read_ts: float = 0.0
        self._processing_fps: float = 0.0
        self._connection_params: Optional[dict] = None

    @property
    def camera_manager(self) -> CameraManager:
        return self._camera_mgr

    @property
    def is_open(self) -> bool:
        if self._metadata is not None and self._metadata.source_type == "webcam":
            return self._camera_mgr.has_open_handle() or (self._cap is not None and self._cap.isOpened())
        return self._cap is not None and self._cap.isOpened()

    @property
    def metadata(self) -> Optional[VideoMetadata]:
        return self._metadata

    @property
    def current_frame_index(self) -> int:
        return self._frame_index

    @property
    def processing_fps(self) -> float:
        return self._processing_fps

    @property
    def active_camera_index(self) -> Optional[int]:
        if (
            self.is_open
            and self._connection_params is not None
            and self._connection_params.get("type") == "webcam"
        ):
            return int(self._connection_params["camera_index"])
        return None

    def discover_cameras(self, indexes: Sequence[int] = SUPPORTED_CAMERA_INDEXES) -> List[CameraDeviceInfo]:
        """Discover available cameras across indexes 0..3 safely."""
        if self._camera_mgr.is_connected():
            return self._camera_mgr.discover_cameras(indexes=indexes)
        return discover_cameras(
            indexes=indexes,
            active_index=self.active_camera_index,
            active_resolution=f"{self._metadata.width}x{self._metadata.height}" if self._metadata else None,
        )

    def open_file(self, file_path: str | Path, display_name: Optional[str] = None) -> Tuple[bool, str]:
        """Open a video file after validating format and stream readability."""
        self.release()
        path = Path(file_path)
        if not path.exists():
            return False, f"Video file not found: {path}"

        ok, err = validate_video_extension(path.name)
        if not ok:
            return False, err

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return False, f"Unable to decode video file '{path.name}'. File may be corrupted or unsupported."

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 240:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            cap.release()
            return False, f"Video '{path.name}' contains no readable frames."
        if width == 0 or height == 0:
            height, width = test_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        duration_sec = (total_frames / fps) if (total_frames > 0 and fps > 0) else 0.0
        self._cap = cap
        self._frame_index = 0
        self._connection_params = {
            "type": "file",
            "file_path": str(path),
            "display_name": display_name or path.name,
        }
        self._metadata = VideoMetadata(
            source_name=display_name or path.name,
            source_type="file",
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
        )
        return True, f"Opened video '{self._metadata.source_name}' ({width}x{height} @ {fps:.1f} FPS)."

    def open_webcam(
        self,
        camera_index: int = 0,
        target_width: int = 640,
        target_height: int = 480,
    ) -> Tuple[bool, str]:
        """Open a local/USB webcam stream via CameraManager."""
        self.release()
        ok, msg = self._camera_mgr.open_camera(
            camera_index=camera_index,
            width=target_width,
            height=target_height,
        )
        if not ok:
            return False, msg

        status = self._camera_mgr.get_status()
        self._frame_index = 0
        self._connection_params = {
            "type": "webcam",
            "camera_index": int(camera_index),
            "target_width": int(target_width),
            "target_height": int(target_height),
        }
        cam_label = f"Camera #{int(camera_index)}"
        self._metadata = VideoMetadata(
            source_name=cam_label,
            source_type="webcam",
            width=status.width,
            height=status.height,
            fps=status.fps,
            total_frames=0,
            duration_sec=0.0,
        )
        return True, msg

    def open_rtsp(self, rtsp_url: str) -> Tuple[bool, str]:
        """Open an optional IP camera RTSP/HTTP stream with graceful error handling."""
        ok_url, err_url = validate_rtsp_url(rtsp_url)
        if not ok_url:
            return False, err_url

        self.release()
        url = rtsp_url.strip()
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            cap.release()
            return False, f"Could not connect to IP camera stream '{url}'. Verify network & URL."

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            cap.release()
            return False, f"Connected to '{url}' but no video frames were received."

        height, width = test_frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 120:
            fps = 20.0

        self._cap = cap
        self._frame_index = 0
        self._connection_params = {"type": "rtsp", "rtsp_url": url}
        self._metadata = VideoMetadata(
            source_name=f"IP Stream ({url[:36]})",
            source_type="rtsp",
            width=width,
            height=height,
            fps=fps,
            total_frames=0,
            duration_sec=0.0,
        )
        return True, f"Connected to IP stream ({width}x{height})."

    def reconnect(self) -> Tuple[bool, str]:
        """Attempt to reconnect to the last configured webcam, RTSP, or file source."""
        params = dict(self._connection_params) if self._connection_params else None
        if not params:
            return False, "No previous camera or stream configuration to reconnect."

        stype = params.get("type")
        if stype == "webcam":
            return self.open_webcam(
                camera_index=params["camera_index"],
                target_width=params.get("target_width", 640),
                target_height=params.get("target_height", 480),
            )
        if stype == "rtsp":
            return self.open_rtsp(params["rtsp_url"])
        if stype == "file":
            return self.open_file(params["file_path"], display_name=params.get("display_name"))
        return False, "Unsupported source type for reconnection."

    def seek_frame(self, frame_idx: int) -> bool:
        """Seek to a specific frame index for file sources."""
        if not self.is_open or self._metadata is None or self._metadata.source_type != "file":
            return False
        target = max(0, frame_idx)
        if self._metadata.total_frames > 0:
            target = min(target, self._metadata.total_frames - 1)
        ok = self._cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        if ok:
            self._frame_index = target
        return bool(ok)

    def read_frame(self, frame_skip: int = 1) -> Tuple[bool, Optional[np.ndarray], int]:
        """Read the next frame (optionally skipping frame_skip - 1 intermediate frames)."""
        if not self.is_open:
            return False, None, self._frame_index

        if self._metadata is not None and self._metadata.source_type == "webcam" and self._camera_mgr.has_open_handle():
            ok, frame, f_idx = self._camera_mgr.read_frame(frame_skip=frame_skip)
            self._frame_index = f_idx
        else:
            skip = max(1, int(frame_skip))
            frame = None
            ok = False
            for _ in range(skip):
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    return False, None, self._frame_index
                self._frame_index += 1

        if not ok or frame is None:
            return False, None, self._frame_index

        now = time.perf_counter()
        if self._last_read_ts > 0:
            dt = now - self._last_read_ts
            if dt > 0:
                inst_fps = 1.0 / dt
                self._processing_fps = (
                    inst_fps if self._processing_fps == 0 else 0.7 * self._processing_fps + 0.3 * inst_fps
                )
        self._last_read_ts = now
        return True, frame, self._frame_index

    def release(self) -> None:
        """Release all VideoCapture and CameraManager resources."""
        self._camera_mgr.close_camera()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None
        self._metadata = None
        self._frame_index = 0
        self._last_read_ts = 0.0
        self._processing_fps = 0.0
