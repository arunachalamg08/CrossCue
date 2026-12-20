"""Central configuration and transparent defaults for CrossCue."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_VIDEO_DIR = DATA_DIR / "sample_videos"
ASSETS_DIR = BASE_DIR / "assets"
LOGS_DIR = BASE_DIR / "logs"
DB_PATH = LOGS_DIR / "crosscue_events.db"

for _dir in (DATA_DIR, SAMPLE_VIDEO_DIR, ASSETS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

APP_NAME = "CROSSCUE"
TAGLINE = "Predict the Danger. Warn Before the Collision."
SUBTITLE = "AI-Powered Predictive Pedestrian and Two-Wheeler Safety System"
HACKATHON_THEME = "Protecting Two-Wheeler Riders and Pedestrians"

# Target COCO class IDs used by Ultralytics YOLO
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

PEDESTRIAN_CLASS_IDS = {0}
TWO_WHEELER_CLASS_IDS = {1, 3}
MOTORCYCLE_CLASS_IDS = {3}
MOTORIZED_VEHICLE_CLASS_IDS = {2, 3, 5, 7}
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}

# Visual palette (Dark Navy theme + traffic signal risk colors)
THEME_COLORS = {
    "bg_primary": "#0A1120",
    "bg_secondary": "#111B33",
    "bg_card": "#16223F",
    "border": "#24355E",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "accent_blue": "#38BDF8",
    "LOW": "#22C55E",
    "MEDIUM": "#F59E0B",
    "HIGH": "#EF4444",
}

# BGR colors for OpenCV frame annotations
BGR_COLORS = {
    "person": (255, 200, 60),
    "motorcycle": (0, 140, 255),
    "bicycle": (255, 220, 100),
    "car": (200, 180, 120),
    "bus": (180, 130, 255),
    "truck": (160, 160, 220),
    "LOW": (94, 197, 34),
    "MEDIUM": (11, 158, 245),
    "HIGH": (68, 68, 239),
    "zone": (248, 189, 56),
    "zone_alert": (68, 68, 239),
}

AVAILABLE_MODELS = ["yolo11n.onnx", "yolov8n.onnx", "yolo11n.pt", "yolov8n.pt", "yolo11s.pt"]
DEFAULT_MODEL_NAME = "yolo11n.onnx"
DEFAULT_CONFIDENCE_THRESHOLD = 0.35
DEFAULT_INFERENCE_SIZE = 640
DEFAULT_FRAME_SKIP = 1
DEFAULT_CAMERA_INDEX = 0
SUPPORTED_CAMERA_INDEXES: Tuple[int, ...] = (0, 1, 2, 3)
CAMERA_RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "640 x 480 (VGA)": (640, 480),
    "1280 x 720 (HD)": (1280, 720),
    "1920 x 1080 (Full HD)": (1920, 1080),
}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

# Default crossing zone in normalized image coordinates [0..1]
DEFAULT_CROSSING_ZONE_RECT: Tuple[float, float, float, float] = (0.22, 0.45, 0.78, 0.88)
DEFAULT_CROSSING_ZONE_POLYGON: List[Tuple[float, float]] = [
    (0.25, 0.45),
    (0.75, 0.45),
    (0.82, 0.88),
    (0.18, 0.88),
]


@dataclass
class RiskConfig:
    """Transparent, configurable thresholds for image-space conflict estimation.

    Scientific Limitations:
    - All spatial distances are normalized image-space distances (fraction of frame
      diagonal) or pixel distances, NOT calibrated real-world road meters.
    - Speeds are image-space pixel/normalized velocities, NOT actual km/h.
    - Time-to-Conflict (TTC) and Post-Encroachment Time (PET) are first-order
      constant-velocity image-space estimates and carry perspective limitations.
    - Risk scores are explainable heuristic indicators, NOT validated collision
      probabilities.
    """

    # Score thresholds
    medium_score_threshold: float = 0.40
    high_score_threshold: float = 0.70

    # Image-space normalized thresholds (fraction of frame diagonal)
    max_interaction_norm_dist: float = 0.45
    close_norm_dist: float = 0.14
    trajectory_intersection_tol: float = 0.10

    # Temporal thresholds (seconds)
    ttc_high_sec: float = 2.0
    ttc_medium_sec: float = 4.5
    ttc_horizon_sec: float = 6.0
    pet_critical_sec: float = 2.5

    # Motion & reliability thresholds
    min_track_points: int = 3
    min_speed_norm_per_sec: float = 0.015
    approach_cosine_min: float = 0.25

    # Temporal smoothing & cooldown
    smoothing_window: int = 3
    alert_cooldown_sec: float = 5.0

    # Component weights (sum to 1.0 before capped vehicle modifier)
    weight_ttc: float = 0.35
    weight_trajectory: float = 0.25
    weight_zone: float = 0.20
    weight_distance: float = 0.10
    weight_pet: float = 0.10
    two_wheeler_modifier: float = 1.12


@dataclass
class AppSettings:
    """Runtime settings persisted in Streamlit session state."""

    model_name: str = DEFAULT_MODEL_NAME
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    inference_size: int = DEFAULT_INFERENCE_SIZE
    frame_skip: int = DEFAULT_FRAME_SKIP
    track_history_len: int = 30
    mute_audio: bool = False
    device_preference: str = "auto"
    risk_config: RiskConfig = field(default_factory=RiskConfig)
