"""Virtual Pedestrian Crossing Zone Module for CrossCue.

Defines configurable rectangular or polygon crossing zones in normalized
coordinates [0..1], detects pedestrian entry and vehicle approach, and draws
clear visual overlays on video frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from config import BGR_COLORS, DEFAULT_CROSSING_ZONE_POLYGON

NormalizedPoint = Tuple[float, float]
PixelPoint = Tuple[int, int]


ZONE_PRESETS: Dict[str, List[NormalizedPoint]] = {
    "Default Center Crosswalk": list(DEFAULT_CROSSING_ZONE_POLYGON),
    "Wide Market Road": [(0.12, 0.48), (0.88, 0.48), (0.92, 0.88), (0.08, 0.88)],
    "Bus Stop Approach (Right)": [(0.45, 0.42), (0.92, 0.42), (0.95, 0.86), (0.40, 0.86)],
    "Compact Urban Junction": [(0.30, 0.50), (0.70, 0.50), (0.75, 0.84), (0.25, 0.84)],
}


def rectangle_to_polygon(x1: float, y1: float, x2: float, y2: float) -> List[NormalizedPoint]:
    """Convert normalized rectangle bounds (x1, y1, x2, y2) into a 4-vertex polygon."""
    left, right = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    top, bottom = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def parse_polygon_string(raw: str) -> Tuple[Optional[List[NormalizedPoint]], str]:
    """Parse semicolon-separated normalized points like '0.25,0.45; 0.75,0.45; 0.8,0.85; 0.2,0.85'."""
    try:
        points: List[NormalizedPoint] = []
        for token in raw.strip().split(";"):
            token = token.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(",")]
            if len(parts) != 2:
                return None, f"Invalid coordinate pair '{token}'. Expected 'x,y'."
            x = float(parts[0])
            y = float(parts[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return None, f"Coordinate ({x}, {y}) must be within [0.0, 1.0]."
            points.append((x, y))
        if len(points) < 3:
            return None, "Polygon crossing zone requires at least 3 vertices."
        return points, ""
    except ValueError as exc:
        return None, f"Could not parse polygon coordinates: {exc}"


@dataclass
class CrossingZone:
    """Represents a virtual pedestrian crossing zone in normalized coordinates."""

    points: List[NormalizedPoint] = field(default_factory=lambda: list(DEFAULT_CROSSING_ZONE_POLYGON))
    name: str = "Default Center Crosswalk"
    mode: str = "polygon"  # "rectangle" or "polygon"

    def to_pixel_polygon(self, frame_shape: Tuple[int, ...]) -> np.ndarray:
        """Project normalized polygon vertices onto pixel coordinates for frame_shape."""
        h, w = frame_shape[:2]
        pts = [
            [int(round(max(0.0, min(1.0, x)) * w)), int(round(max(0.0, min(1.0, y)) * h))]
            for x, y in self.points
        ]
        return np.array(pts, dtype=np.int32)

    def centroid_normalized(self) -> NormalizedPoint:
        """Return the geometric centroid of the crossing zone in normalized coordinates."""
        if not self.points:
            return (0.5, 0.65)
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def contains_normalized_point(self, norm_pt: NormalizedPoint) -> bool:
        """Check whether a normalized (x, y) point lies inside or on the crossing zone."""
        if len(self.points) < 3:
            return False
        poly = np.array([[int(round(px * 1000)), int(round(py * 1000))] for px, py in self.points], dtype=np.int32)
        test_pt = (float(norm_pt[0] * 1000.0), float(norm_pt[1] * 1000.0))
        return cv2.pointPolygonTest(poly, test_pt, False) >= 0

    def contains_pixel_point(self, pixel_pt: Tuple[float, float], frame_shape: Tuple[int, ...]) -> bool:
        """Check whether a pixel (x, y) point lies inside or on the crossing zone."""
        h, w = frame_shape[:2]
        if w <= 0 or h <= 0:
            return False
        return self.contains_normalized_point((pixel_pt[0] / float(w), pixel_pt[1] / float(h)))

    def bbox_enters_zone(self, bbox_xyxy: Sequence[float], frame_shape: Tuple[int, ...]) -> bool:
        """Check pedestrian/object zone entry using foot-point (bottom-center) and center."""
        x1, y1, x2, y2 = bbox_xyxy
        foot_x = (x1 + x2) * 0.5
        foot_y = y2
        center_x = (x1 + x2) * 0.5
        center_y = (y1 + y2) * 0.5
        return (
            self.contains_pixel_point((foot_x, foot_y), frame_shape)
            or self.contains_pixel_point((center_x, center_y), frame_shape)
        )

    def distance_to_zone_normalized(self, norm_pt: NormalizedPoint) -> float:
        """Signed/unsigned Euclidean distance in normalized coordinates from point to zone boundary (0 if inside)."""
        if len(self.points) < 3:
            return 1.0
        poly = np.array([[int(round(px * 1000)), int(round(py * 1000))] for px, py in self.points], dtype=np.int32)
        dist = cv2.pointPolygonTest(poly, (float(norm_pt[0] * 1000.0), float(norm_pt[1] * 1000.0)), True)
        if dist >= 0:
            return 0.0
        return abs(dist) / 1000.0

    def is_trajectory_approaching(
        self,
        norm_pos: NormalizedPoint,
        norm_vel: Tuple[float, float],
        horizon_sec: float = 4.0,
        min_speed: float = 0.015,
    ) -> Tuple[bool, Optional[float]]:
        """Estimate whether a moving object will enter or pass near the crossing zone.

        Returns (is_approaching, estimated_time_to_zone_sec).
        """
        if self.contains_normalized_point(norm_pos):
            return True, 0.0

        vx, vy = norm_vel
        speed = float(np.hypot(vx, vy))
        if speed < min_speed:
            return False, None

        # Sample future positions along constant-velocity ray up to horizon_sec
        steps = 16
        dt = horizon_sec / steps
        for step in range(1, steps + 1):
            t = step * dt
            fx = norm_pos[0] + vx * t
            fy = norm_pos[1] + vy * t
            if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
                break
            if self.contains_normalized_point((fx, fy)) or self.distance_to_zone_normalized((fx, fy)) <= 0.03:
                return True, t

        # Also check if moving closer to zone centroid
        cx, cy = self.centroid_normalized()
        to_zone = np.array([cx - norm_pos[0], cy - norm_pos[1]], dtype=float)
        dist_to_centroid = float(np.linalg.norm(to_zone))
        if dist_to_centroid > 1e-6:
            cos_sim = float(np.dot(np.array([vx, vy]) / speed, to_zone / dist_to_centroid))
            if cos_sim > 0.55 and dist_to_centroid <= 0.45:
                est_t = self.distance_to_zone_normalized(norm_pos) / speed
                if est_t <= horizon_sec:
                    return True, est_t

        return False, None

    def draw_overlay(
        self,
        frame: np.ndarray,
        risk_level: str = "LOW",
        pedestrians_in_zone: int = 0,
        vehicles_approaching: int = 0,
    ) -> np.ndarray:
        """Render the semi-transparent crossing zone polygon and status label on frame."""
        if frame is None or len(self.points) < 3:
            return frame

        overlay = frame.copy()
        poly = self.to_pixel_polygon(frame.shape)
        color = BGR_COLORS.get(risk_level, BGR_COLORS["zone"])
        if risk_level == "LOW":
            color = BGR_COLORS["zone"]

        cv2.fillPoly(overlay, [poly], color)
        alpha = 0.22 if risk_level == "HIGH" else (0.16 if risk_level == "MEDIUM" else 0.12)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
        cv2.polylines(frame, [poly], isClosed=True, color=color, thickness=2)

        # Draw subtle crosswalk stripes inside bounding region header/label
        top_pt = tuple(poly[np.argmin(poly[:, 1])])
        label_x = max(10, int(top_pt[0]) - 80)
        label_y = max(24, int(top_pt[1]) - 8)
        label = f"CROSSING ZONE | Ped: {pedestrians_in_zone} | Appr Veh: {vehicles_approaching}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (label_x - 4, label_y - th - 6), (label_x + tw + 6, label_y + 4), (16, 26, 48), -1)
        cv2.putText(frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return frame
