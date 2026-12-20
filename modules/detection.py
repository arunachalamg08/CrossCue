"""AI Object Detection Module for CrossCue.

Supports real pretrained YOLO object detection via:
1. ONNX Runtime (`yolo11n.onnx` / `yolov8n.onnx`) — default CPU-compatible engine
   that runs reliably even on Windows systems where PyTorch DLLs are restricted.
2. Ultralytics PyTorch (`yolo11n.pt` / `yolov8n.pt`) — used when selected and
   supported by the host environment (automatically enabling CUDA GPU if available).

Detects COCO classes: person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7).
Never generates fake bounding boxes or hardcodes detection counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    BASE_DIR,
    BGR_COLORS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_INFERENCE_SIZE,
    DEFAULT_MODEL_NAME,
    MOTORIZED_VEHICLE_CLASS_IDS,
    PEDESTRIAN_CLASS_IDS,
    TARGET_CLASSES,
    TWO_WHEELER_CLASS_IDS,
    VEHICLE_CLASS_IDS,
)


@dataclass
class Detection:
    """Single object detection emitted by YOLO."""

    class_id: int
    class_name: str
    category: str  # "pedestrian", "two_wheeler", or "other_vehicle"
    is_motorized: bool
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    center_xy: Tuple[float, float]
    foot_xy: Tuple[float, float]


@dataclass
class DetectionSummary:
    """Aggregated per-frame object counts."""

    total_objects: int = 0
    pedestrians: int = 0
    motorcycles: int = 0
    bicycles: int = 0
    cars: int = 0
    buses: int = 0
    trucks: int = 0
    motorized_vehicles: int = 0
    total_vehicles: int = 0


def classify_role(class_id: int) -> Tuple[str, bool]:
    """Return (category, is_motorized) for a COCO class ID."""
    if class_id in PEDESTRIAN_CLASS_IDS:
        return "pedestrian", False
    if class_id in TWO_WHEELER_CLASS_IDS:
        return "two_wheeler", class_id in MOTORIZED_VEHICLE_CLASS_IDS
    return "other_vehicle", class_id in MOTORIZED_VEHICLE_CLASS_IDS


def resolve_device(preference: str = "auto", backend_hint: str = "onnx") -> str:
    """Select CUDA GPU automatically when available and compatible, else CPU."""
    if preference == "cpu":
        return "cpu"
    if backend_hint == "onnx":
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                return "cuda:0"
        except Exception:
            pass
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def summarize_detections(detections: List[Detection]) -> DetectionSummary:
    """Compute counts by class and road-user role from real detections."""
    summary = DetectionSummary()
    for det in detections:
        summary.total_objects += 1
        if det.class_id == 0:
            summary.pedestrians += 1
        elif det.class_id == 3:
            summary.motorcycles += 1
        elif det.class_id == 1:
            summary.bicycles += 1
        elif det.class_id == 2:
            summary.cars += 1
        elif det.class_id == 5:
            summary.buses += 1
        elif det.class_id == 7:
            summary.trucks += 1

        if det.is_motorized:
            summary.motorized_vehicles += 1
        if det.class_id in VEHICLE_CLASS_IDS:
            summary.total_vehicles += 1
    return summary


def _letterbox(
    frame_bgr: np.ndarray, new_shape: Tuple[int, int] = (640, 640)
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad BGR image while preserving aspect ratio (Ultralytics letterbox)."""
    h, w = frame_bgr.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / float(w), target_h / float(h))
    unpad_w = int(round(w * scale))
    unpad_h = int(round(h * scale))
    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(frame_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    # Guarantee exact output shape even on odd dimensions
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        scale_x = target_w / float(w)
        scale_y = target_h / float(h)
        scale = min(scale_x, scale_y)
    return padded, scale, (left, top)


# Module-level cache prevents loading duplicate YOLO models across reruns
_MODEL_CACHE: Dict[Tuple[str, str], Dict[str, object]] = {}


class YOLODetector:
    """Loads and executes pretrained YOLO weights via ONNX Runtime or Ultralytics PyTorch."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device_preference: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device_preference = device_preference
        hint = "onnx" if model_name.lower().endswith(".onnx") else "ultralytics"
        self.device = resolve_device(device_preference, backend_hint=hint)
        self.backend: str = "none"  # "onnx" or "ultralytics"
        self.model = None
        self.ort_session = None
        self.ort_input_name: str = "images"
        self.ort_input_hw: Tuple[int, int] = (640, 640)
        self.load_error: Optional[str] = None
        self.load_model(model_name, device_preference)

    def _resolve_model_path(self, model_name: str) -> Path:
        p = Path(model_name)
        if p.exists():
            return p
        candidate = BASE_DIR / model_name
        return candidate

    def load_model(self, model_name: str, device_preference: str = "auto") -> Tuple[bool, str]:
        """Load or retrieve cached YOLO model weights with graceful fallback and clear errors."""
        self.model_name = model_name
        self.device_preference = device_preference
        hint = "onnx" if model_name.lower().endswith(".onnx") else "ultralytics"
        self.device = resolve_device(device_preference, backend_hint=hint)
        self.model = None
        self.ort_session = None
        self.backend = "none"

        cache_key = (model_name, self.device)
        if cache_key in _MODEL_CACHE:
            cached = _MODEL_CACHE[cache_key]
            self.backend = str(cached["backend"])
            self.model = cached.get("model")
            self.ort_session = cached.get("ort_session")
            self.ort_input_name = str(cached.get("ort_input_name", "images"))
            self.ort_input_hw = tuple(cached.get("ort_input_hw", (640, 640)))  # type: ignore[arg-type]
            self.load_error = None
            return True, f"Loaded cached {self.backend.upper()} model '{model_name}' on {self.device.upper()}."

        # Prefer ONNX Runtime for .onnx models, or automatically switch to .onnx if .pt is blocked
        if model_name.lower().endswith(".onnx"):
            return self._load_onnx(model_name, cache_key)

        ok, msg = self._load_ultralytics(model_name, cache_key)
        if ok:
            return True, msg

        # Automatic fallback to matching .onnx weights if PyTorch/Ultralytics is blocked
        onnx_fallback = Path(model_name).stem + ".onnx"
        if self._resolve_model_path(onnx_fallback).exists():
            fb_ok, fb_msg = self._load_onnx(onnx_fallback, (onnx_fallback, "cpu"))
            if fb_ok:
                self.model_name = onnx_fallback
                return True, f"PyTorch backend unavailable; using pretrained '{onnx_fallback}' via ONNX Runtime."

        return False, msg

    def _load_onnx(self, model_name: str, cache_key: Tuple[str, str]) -> Tuple[bool, str]:
        model_path = self._resolve_model_path(model_name)
        if not model_path.exists():
            self.load_error = (
                f"YOLO ONNX weights '{model_name}' not found at '{model_path}'. "
                "Place the pretrained .onnx file in the project root or select an available model in Settings."
            )
            return False, self.load_error

        try:
            import onnxruntime as ort
        except ImportError as exc:
            self.load_error = (
                f"onnxruntime is not installed ({exc}). Run 'python -m pip install onnxruntime'."
            )
            return False, self.load_error

        try:
            avail = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if self.device_preference != "cpu" and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self.device = "cuda:0"
            else:
                self.device = "cpu"

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
            inp = session.get_inputs()[0]
            shape = inp.shape
            in_h = int(shape[2]) if isinstance(shape[2], int) else 640
            in_w = int(shape[3]) if isinstance(shape[3], int) else 640

            self.backend = "onnx"
            self.ort_session = session
            self.ort_input_name = inp.name
            self.ort_input_hw = (in_h, in_w)
            self.load_error = None
            _MODEL_CACHE[cache_key] = {
                "backend": "onnx",
                "ort_session": session,
                "ort_input_name": inp.name,
                "ort_input_hw": (in_h, in_w),
            }
            return True, f"Model '{model_name}' ready via ONNX Runtime ({self.device.upper()})."
        except Exception as exc:
            self.load_error = f"Failed to initialize ONNX model '{model_name}': {exc}"
            return False, self.load_error

    def _load_ultralytics(self, model_name: str, cache_key: Tuple[str, str]) -> Tuple[bool, str]:
        try:
            from ultralytics import YOLO
        except Exception as exc:
            self.load_error = (
                f"Ultralytics PyTorch runtime could not be loaded ({exc}). "
                "Use an ONNX model (e.g., yolo11n.onnx) for CPU inference."
            )
            return False, self.load_error

        try:
            model = YOLO(model_name)
            try:
                model.to(self.device)
            except Exception:
                self.device = "cpu"
                model.to("cpu")
            self.backend = "ultralytics"
            self.model = model
            self.load_error = None
            _MODEL_CACHE[(model_name, self.device)] = {
                "backend": "ultralytics",
                "model": model,
            }
            return True, f"Model '{model_name}' ready via Ultralytics ({self.device.upper()})."
        except Exception as exc:
            self.load_error = f"Could not load YOLO weights '{model_name}': {exc}"
            return False, self.load_error

    @property
    def is_ready(self) -> bool:
        if self.load_error is not None:
            return False
        if self.backend == "onnx":
            return self.ort_session is not None
        if self.backend == "ultralytics":
            return self.model is not None
        return False

    def reset_tracker_state(self) -> None:
        """Reset Ultralytics predictor/tracker state when switching video streams."""
        if self.model is not None and hasattr(self.model, "predictor"):
            self.model.predictor = None

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
    ) -> Tuple[List[Detection], DetectionSummary]:
        """Run single-frame YOLO object detection using the active backend."""
        if not self.is_ready or frame is None or frame.size == 0:
            return [], DetectionSummary()

        if self.backend == "onnx":
            return self._detect_onnx(frame, conf_threshold=conf_threshold)
        return self._detect_ultralytics(frame, conf_threshold=conf_threshold, imgsz=imgsz)

    def _detect_onnx(
        self,
        frame: np.ndarray,
        conf_threshold: float,
        iou_threshold: float = 0.45,
    ) -> Tuple[List[Detection], DetectionSummary]:
        """Run real YOLOv8/YOLO11 ONNX tensor inference and NMS decoding."""
        orig_h, orig_w = frame.shape[:2]
        in_h, in_w = self.ort_input_hw
        padded, scale, (pad_x, pad_y) = _letterbox(frame, (in_h, in_w))

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # [1, 3, H, W]

        outputs = self.ort_session.run(None, {self.ort_input_name: blob})
        preds = np.asarray(outputs[0])
        if preds.ndim == 3:
            preds = preds[0]
        # Ultralytics ONNX export shape is [84, N] -> transpose to [N, 84]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            return [], DetectionSummary()

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        target_ids = sorted(TARGET_CLASSES.keys())

        # Extract highest score among target road-user COCO classes
        target_scores = class_scores[:, target_ids]
        best_local_idx = np.argmax(target_scores, axis=1)
        best_scores = target_scores[np.arange(len(target_scores)), best_local_idx]

        mask = best_scores >= float(conf_threshold)
        if not np.any(mask):
            return [], DetectionSummary()

        filtered_xywh = boxes_xywh[mask]
        filtered_scores = best_scores[mask]
        filtered_cls = np.array([target_ids[i] for i in best_local_idx[mask]], dtype=int)

        # Convert cx, cy, w, h (input space) -> x1, y1, w, h (original frame space)
        cx = (filtered_xywh[:, 0] - pad_x) / scale
        cy = (filtered_xywh[:, 1] - pad_y) / scale
        bw = filtered_xywh[:, 2] / scale
        bh = filtered_xywh[:, 3] / scale
        x1 = np.clip(cx - bw * 0.5, 0.0, float(orig_w))
        y1 = np.clip(cy - bh * 0.5, 0.0, float(orig_h))
        x2 = np.clip(cx + bw * 0.5, 0.0, float(orig_w))
        y2 = np.clip(cy + bh * 0.5, 0.0, float(orig_h))

        nms_boxes = [[float(bx), float(by), float(x2i - bx), float(y2i - by)] for bx, by, x2i, y2i in zip(x1, y1, x2, y2)]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            filtered_scores.tolist(),
            float(conf_threshold),
            float(iou_threshold),
        )

        detections: List[Detection] = []
        if len(indices) > 0:
            flat_idx = np.asarray(indices).flatten().tolist()
            for idx in flat_idx:
                cls_id = int(filtered_cls[idx])
                conf = float(filtered_scores[idx])
                bx1, by1, bx2, by2 = float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])
                if (bx2 - bx1) < 2 or (by2 - by1) < 2:
                    continue
                bcx = (bx1 + bx2) * 0.5
                bcy = (by1 + by2) * 0.5
                category, is_motorized = classify_role(cls_id)
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=TARGET_CLASSES[cls_id],
                        category=category,
                        is_motorized=is_motorized,
                        confidence=conf,
                        bbox_xyxy=(bx1, by1, bx2, by2),
                        center_xy=(bcx, bcy),
                        foot_xy=(bcx, by2),
                    )
                )

        return detections, summarize_detections(detections)

    def _detect_ultralytics(
        self,
        frame: np.ndarray,
        conf_threshold: float,
        imgsz: int,
    ) -> Tuple[List[Detection], DetectionSummary]:
        target_ids = sorted(TARGET_CLASSES.keys())
        results = self.model.predict(
            source=frame,
            conf=float(conf_threshold),
            imgsz=int(imgsz),
            classes=target_ids,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            for xyxy, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                if cls_id not in TARGET_CLASSES:
                    continue
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                cx = (x1 + x2) * 0.5
                cy = (y1 + y2) * 0.5
                category, is_motorized = classify_role(int(cls_id))
                detections.append(
                    Detection(
                        class_id=int(cls_id),
                        class_name=TARGET_CLASSES[int(cls_id)],
                        category=category,
                        is_motorized=is_motorized,
                        confidence=float(conf),
                        bbox_xyxy=(x1, y1, x2, y2),
                        center_xy=(cx, cy),
                        foot_xy=(cx, y2),
                    )
                )

        return detections, summarize_detections(detections)

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Draw detection bounding boxes, class labels, and confidence scores."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            color = BGR_COLORS.get(det.class_name, (200, 200, 200))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            role_tag = "VRU" if det.category == "pedestrian" else ("2W" if det.category == "two_wheeler" else "VEH")
            label = f"{det.class_name} [{role_tag}] {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 6, y1)
            cv2.rectangle(annotated, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
            cv2.putText(annotated, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 17, 32), 1, cv2.LINE_AA)
        return annotated
