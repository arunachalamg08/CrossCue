"""Intelligent Pedestrian-Vehicle Conflict Prediction Module for CrossCue.

Implements an explainable, movement-based image-space conflict risk engine:
- Relative distance and closing-rate analysis
- Constant-velocity trajectory intersection & Closest Point of Approach (CPA)
- Image-space Time-to-Conflict (TTC) estimation
- Post-Encroachment Time (PET) estimation for sequential crossing-zone overlap
- Crossing-zone entry (pedestrian) and approach (motorcycle/vehicle) detection
- Temporal smoothing and per-pair alert cooldowns

Scientific Disclaimers:
- Image-space distances (pixels / normalized frame diagonal) are NOT calibrated
  real-world road distances in meters.
- Image-space velocities are NOT real-world speeds in km/h.
- TTC and PET are first-order constant-velocity estimates subject to camera
  perspective distortion.
- Risk scores are transparent heuristic indicators, NOT validated collision
  probabilities.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import BGR_COLORS, RiskConfig
from modules.crossing_zone import CrossingZone
from modules.tracking import TrackedObject


@dataclass
class PairConflictAssessment:
    """Detailed, explainable risk assessment for one (pedestrian, vehicle) pair."""

    pedestrian_id: int
    vehicle_id: int
    vehicle_class: str
    is_two_wheeler: bool
    raw_score: float
    smoothed_score: float
    risk_level: str  # "LOW", "MEDIUM", "HIGH"
    norm_distance: float
    pixel_distance: float
    closing_speed_norm: float
    ttc_est_sec: Optional[float]
    ttc_reliable: bool
    pet_est_sec: Optional[float]
    ped_in_zone: bool
    veh_in_zone: bool
    veh_approaching_zone: bool
    trajectories_converge: bool
    conflict_point_norm: Tuple[float, float]
    conflict_point_px: Tuple[int, int]
    explanation: str
    should_log_event: bool = False


@dataclass
class FrameRiskResult:
    """Aggregated risk assessment across all tracked road users in a frame."""

    frame_idx: int
    timestamp_sec: float
    overall_score: float
    overall_risk_level: str  # "LOW", "MEDIUM", "HIGH"
    pedestrians_in_zone: int
    vehicles_approaching_zone: int
    active_assessments: List[PairConflictAssessment]
    highest_risk_pair: Optional[PairConflictAssessment]
    loggable_events: List[PairConflictAssessment]
    summary_explanation: str


@dataclass
class _ZoneVisit:
    track_id: int
    role: str  # "pedestrian" or "vehicle"
    class_name: str
    is_two_wheeler: bool
    last_ts: float
    norm_pos: Tuple[float, float]


class ConflictRiskEngine:
    """Movement-based, explainable pedestrian-vehicle conflict prediction engine."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config or RiskConfig()
        self._pair_score_history: Dict[Tuple[int, int], Deque[float]] = {}
        self._pair_last_alert_ts: Dict[Tuple[int, int], float] = {}
        self._global_score_history: Deque[float] = deque(maxlen=max(1, self.config.smoothing_window))
        self._zone_visits: Dict[int, _ZoneVisit] = {}
        self._recent_tracks: Dict[int, TrackedObject] = {}

    def reset(self) -> None:
        """Reset smoothing buffers, cooldown timers, track coasting, and PET zone memory."""
        self._pair_score_history.clear()
        self._pair_last_alert_ts.clear()
        self._global_score_history = deque(maxlen=max(1, self.config.smoothing_window))
        self._zone_visits.clear()
        self._recent_tracks.clear()

    def update_config(self, config: RiskConfig) -> None:
        """Update thresholds dynamically while keeping compatible smoothing buffer size."""
        self.config = config
        self._global_score_history = deque(
            list(self._global_score_history)[-max(1, config.smoothing_window) :],
            maxlen=max(1, config.smoothing_window),
        )

    def _classify_level(self, score: float) -> str:
        if score >= self.config.high_score_threshold:
            return "HIGH"
        if score >= self.config.medium_score_threshold:
            return "MEDIUM"
        return "LOW"

    def _compute_cpa_and_ttc(
        self,
        p_pos: np.ndarray,
        p_vel: np.ndarray,
        v_pos: np.ndarray,
        v_vel: np.ndarray,
    ) -> Tuple[float, Optional[float], float, bool, Tuple[float, float], bool]:
        """Compute Closest Point of Approach (CPA), closing speed, and image-space TTC.

        Returns:
            (closing_speed, ttc_sec, min_sep_norm, trajectories_converge, conflict_pt_norm, ttc_reliable)
        """
        r = p_pos - v_pos  # relative position
        dist = float(np.linalg.norm(r))
        v_rel = p_vel - v_vel  # relative velocity
        rel_speed_sq = float(np.dot(v_rel, v_rel))
        rel_speed = float(np.sqrt(rel_speed_sq))

        # Closing speed: positive when distance is decreasing
        closing_speed = float(-np.dot(r, v_rel) / dist) if dist > 1e-6 else 0.0

        p_speed = float(np.linalg.norm(p_vel))
        v_speed = float(np.linalg.norm(v_vel))
        motion_reliable = (p_speed >= self.config.min_speed_norm_per_sec) or (
            v_speed >= self.config.min_speed_norm_per_sec
        )

        if not motion_reliable or rel_speed < self.config.min_speed_norm_per_sec:
            mid = ((p_pos + v_pos) * 0.5).tolist()
            return closing_speed, None, dist, False, (float(mid[0]), float(mid[1])), False

        # Time to Closest Point of Approach: t* = -(r . v_rel) / |v_rel|^2
        t_cpa = float(-np.dot(r, v_rel) / rel_speed_sq)

        # Objects are moving away from each other if t_cpa <= 0
        if t_cpa <= 0.0:
            mid = ((p_pos + v_pos) * 0.5).tolist()
            return closing_speed, None, dist, False, (float(mid[0]), float(mid[1])), True

        t_clamped = min(t_cpa, self.config.ttc_horizon_sec)
        p_future = p_pos + p_vel * t_clamped
        v_future = v_pos + v_vel * t_clamped
        min_sep = float(np.linalg.norm(p_future - v_future))
        conflict_pt = ((p_future + v_future) * 0.5).tolist()
        conflict_norm = (
            float(np.clip(conflict_pt[0], 0.0, 1.0)),
            float(np.clip(conflict_pt[1], 0.0, 1.0)),
        )

        converges = (
            closing_speed > self.config.min_speed_norm_per_sec * 0.5
            and min_sep <= self.config.trajectory_intersection_tol
            and t_cpa <= self.config.ttc_horizon_sec
        )

        ttc_est = t_cpa if (t_cpa <= self.config.ttc_horizon_sec and min_sep <= self.config.trajectory_intersection_tol * 1.5) else None
        return closing_speed, ttc_est, min_sep, converges, conflict_norm, True

    def _compute_pet_estimate(
        self,
        ped: TrackedObject,
        veh: TrackedObject,
        ped_in_zone: bool,
        veh_in_zone: bool,
        timestamp_sec: float,
    ) -> Optional[float]:
        """Estimate Post-Encroachment Time (PET) if pedestrian & vehicle sequentially occupy the zone."""
        if ped_in_zone and veh_in_zone:
            return 0.0

        ped_visit = self._zone_visits.get(ped.track_id)
        veh_visit = self._zone_visits.get(veh.track_id)

        if ped_in_zone and veh_visit is not None:
            dt = abs(timestamp_sec - veh_visit.last_ts)
            if dt <= self.config.pet_critical_sec * 2.0:
                return dt
        if veh_in_zone and ped_visit is not None:
            dt = abs(timestamp_sec - ped_visit.last_ts)
            if dt <= self.config.pet_critical_sec * 2.0:
                return dt
        if ped_visit is not None and veh_visit is not None:
            dt = abs(ped_visit.last_ts - veh_visit.last_ts)
            if dt <= self.config.pet_critical_sec * 1.5:
                return dt
        return None

    def _apply_temporary_loss_coasting(
        self,
        tracks: List[TrackedObject],
        frame_shape: Tuple[int, ...],
        frame_idx: int,
        timestamp_sec: float,
        max_coast_frames: int = 3,
        max_coast_sec: float = 0.6,
    ) -> List[TrackedObject]:
        """Coast recently active tracks across brief 1-3 frame detection dropouts."""
        h, w = frame_shape[:2]
        active_ids = {t.track_id for t in tracks}
        effective = list(tracks)

        for tr in tracks:
            self._recent_tracks[tr.track_id] = tr

        expired_ids: List[int] = []
        for tid, prev_tr in self._recent_tracks.items():
            if tid in active_ids:
                continue
            gap_frames = frame_idx - prev_tr.last_seen_frame
            gap_sec = timestamp_sec - prev_tr.last_seen_ts
            if (
                1 <= gap_frames <= max_coast_frames
                and 0.0 <= gap_sec <= max_coast_sec
                and len(prev_tr.history) >= self.config.min_track_points
            ):
                coasted = deepcopy(prev_tr)
                coasted.is_active = False
                coasted.frames_missing = gap_frames
                nx = float(np.clip(prev_tr.norm_foot[0] + prev_tr.velocity_norm[0] * gap_sec, 0.0, 1.0))
                ny = float(np.clip(prev_tr.norm_foot[1] + prev_tr.velocity_norm[1] * gap_sec, 0.0, 1.0))
                dx_px = (nx - prev_tr.norm_foot[0]) * w
                dy_px = (ny - prev_tr.norm_foot[1]) * h
                x1, y1, x2, y2 = prev_tr.bbox_xyxy
                coasted.bbox_xyxy = (x1 + dx_px, y1 + dy_px, x2 + dx_px, y2 + dy_px)
                coasted.norm_foot = (nx, ny)
                coasted.foot_px = (nx * w, ny * h)
                coasted.center_px = (prev_tr.center_px[0] + dx_px, prev_tr.center_px[1] + dy_px)
                coasted.norm_center = (coasted.center_px[0] / max(1.0, float(w)), coasted.center_px[1] / max(1.0, float(h)))
                effective.append(coasted)
            elif gap_frames > max_coast_frames or gap_sec > max_coast_sec or gap_frames < 0:
                expired_ids.append(tid)

        for tid in expired_ids:
            del self._recent_tracks[tid]

        return effective

    def analyze_frame(
        self,
        tracks: List[TrackedObject],
        crossing_zone: CrossingZone,
        frame_shape: Tuple[int, ...],
        frame_idx: int,
        timestamp_sec: float,
    ) -> FrameRiskResult:
        """Analyze all tracked pedestrians and vehicles for crossing conflicts."""
        h, w = frame_shape[:2]
        diag = float(np.hypot(max(1, w), max(1, h)))

        effective_tracks = self._apply_temporary_loss_coasting(
            tracks=tracks,
            frame_shape=frame_shape,
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
        )

        pedestrians = [t for t in effective_tracks if t.category == "pedestrian"]
        vehicles = [t for t in effective_tracks if t.category in ("two_wheeler", "other_vehicle")]

        ped_zone_flags: Dict[int, bool] = {}
        veh_zone_flags: Dict[int, bool] = {}
        veh_approach_flags: Dict[int, Tuple[bool, Optional[float]]] = {}

        pedestrians_in_zone = 0
        vehicles_approaching_zone = 0

        for ped in pedestrians:
            in_z = crossing_zone.bbox_enters_zone(ped.bbox_xyxy, frame_shape)
            ped_zone_flags[ped.track_id] = in_z
            if in_z:
                pedestrians_in_zone += 1
                self._zone_visits[ped.track_id] = _ZoneVisit(
                    track_id=ped.track_id,
                    role="pedestrian",
                    class_name=ped.class_name,
                    is_two_wheeler=False,
                    last_ts=timestamp_sec,
                    norm_pos=ped.norm_foot,
                )

        for veh in vehicles:
            in_z = crossing_zone.bbox_enters_zone(veh.bbox_xyxy, frame_shape)
            veh_zone_flags[veh.track_id] = in_z
            if in_z:
                self._zone_visits[veh.track_id] = _ZoneVisit(
                    track_id=veh.track_id,
                    role="vehicle",
                    class_name=veh.class_name,
                    is_two_wheeler=(veh.category == "two_wheeler"),
                    last_ts=timestamp_sec,
                    norm_pos=veh.norm_foot,
                )
            appr, t_zone = crossing_zone.is_trajectory_approaching(
                veh.norm_foot,
                veh.velocity_norm,
                horizon_sec=self.config.ttc_horizon_sec,
                min_speed=self.config.min_speed_norm_per_sec,
            )
            veh_approach_flags[veh.track_id] = (appr, t_zone)
            if appr:
                vehicles_approaching_zone += 1

        # Prune old zone visits beyond 15s
        expired = [tid for tid, zv in self._zone_visits.items() if (timestamp_sec - zv.last_ts) > 15.0]
        for tid in expired:
            del self._zone_visits[tid]

        assessments: List[PairConflictAssessment] = []
        loggable_events: List[PairConflictAssessment] = []

        # Also check sequential PET conflict even if one object already exited the frame
        for ped in pedestrians:
            for veh in vehicles:
                p_pos = np.array(ped.norm_foot, dtype=float)
                v_pos = np.array(veh.norm_foot, dtype=float)
                p_vel = np.array(ped.velocity_norm, dtype=float)
                v_vel = np.array(veh.velocity_norm, dtype=float)

                px_dist = float(np.hypot(ped.foot_px[0] - veh.foot_px[0], ped.foot_px[1] - veh.foot_px[1]))
                norm_dist = px_dist / diag

                ped_in_z = ped_zone_flags.get(ped.track_id, False)
                veh_in_z = veh_zone_flags.get(veh.track_id, False)
                veh_appr, t_veh_zone = veh_approach_flags.get(veh.track_id, (False, None))
                ped_appr, t_ped_zone = crossing_zone.is_trajectory_approaching(
                    ped.norm_foot,
                    ped.velocity_norm,
                    horizon_sec=self.config.ttc_horizon_sec,
                    min_speed=self.config.min_speed_norm_per_sec,
                )

                # Skip far pairs unless both are interacting with the crossing zone
                if norm_dist > self.config.max_interaction_norm_dist and not (ped_in_z and veh_appr):
                    continue

                closing_speed, ttc_cpa, min_sep, converges, conflict_norm, ttc_reliable = self._compute_cpa_and_ttc(
                    p_pos, p_vel, v_pos, v_vel
                )

                # Zone-based shared TTC if both approach the crossing zone AND are not moving apart
                zone_shared_ttc: Optional[float] = None
                is_diverging = closing_speed <= -self.config.min_speed_norm_per_sec * 0.5
                if (
                    not is_diverging
                    and ped_appr
                    and veh_appr
                    and t_ped_zone is not None
                    and t_veh_zone is not None
                ):
                    if abs(t_ped_zone - t_veh_zone) <= self.config.pet_critical_sec and (
                        t_ped_zone > 0.0 or t_veh_zone > 0.0 or closing_speed > 0.0
                    ):
                        zone_shared_ttc = max(
                            0.0,
                            min(t_ped_zone, t_veh_zone)
                            if (ped_in_z or veh_in_z)
                            else max(t_ped_zone, t_veh_zone),
                        )
                        converges = True
                        conflict_norm = crossing_zone.centroid_normalized()
                        ttc_reliable = True

                ttc_est = None if is_diverging else ttc_cpa
                if not is_diverging and zone_shared_ttc is not None:
                    ttc_est = min(ttc_cpa, zone_shared_ttc) if ttc_cpa is not None else zone_shared_ttc

                pet_est = (
                    None
                    if is_diverging
                    else self._compute_pet_estimate(ped, veh, ped_in_z, veh_in_z, timestamp_sec)
                )

                # Component scores [0..1]
                ttc_score = 0.0
                if ttc_est is not None and converges:
                    if ttc_est <= self.config.ttc_high_sec:
                        ttc_score = 1.0
                    elif ttc_est <= self.config.ttc_medium_sec:
                        ratio = (self.config.ttc_medium_sec - ttc_est) / max(
                            0.1, self.config.ttc_medium_sec - self.config.ttc_high_sec
                        )
                        ttc_score = 0.55 + 0.45 * ratio
                    elif ttc_est <= self.config.ttc_horizon_sec:
                        ratio = (self.config.ttc_horizon_sec - ttc_est) / max(
                            0.1, self.config.ttc_horizon_sec - self.config.ttc_medium_sec
                        )
                        ttc_score = 0.15 + 0.40 * ratio

                traj_score = 0.0
                if converges:
                    traj_score = float(np.clip(1.0 - (min_sep / max(0.01, self.config.trajectory_intersection_tol * 1.5)), 0.35, 1.0))
                elif closing_speed > self.config.min_speed_norm_per_sec and (ped_appr or veh_appr):
                    traj_score = 0.30

                zone_score = 0.0
                if ped_in_z and (veh_in_z or veh_appr):
                    zone_score = 1.0
                elif (ped_in_z or ped_appr) and (veh_in_z or veh_appr):
                    zone_score = 0.70 if (ped_in_z or veh_in_z) else 0.45
                elif ped_in_z or veh_appr:
                    zone_score = 0.25

                # Proximity contributes ONLY when motion/zone context indicates interaction
                dist_score = 0.0
                if converges or (ped_in_z and veh_appr) or closing_speed > self.config.min_speed_norm_per_sec:
                    dist_score = float(np.clip(1.0 - (norm_dist / max(0.05, self.config.max_interaction_norm_dist)), 0.0, 1.0))

                pet_score = 0.0
                if pet_est is not None and pet_est <= self.config.pet_critical_sec:
                    pet_score = float(np.clip(1.0 - (pet_est / max(0.2, self.config.pet_critical_sec)), 0.35, 1.0))

                raw_score = (
                    self.config.weight_ttc * ttc_score
                    + self.config.weight_trajectory * traj_score
                    + self.config.weight_zone * zone_score
                    + self.config.weight_distance * dist_score
                    + self.config.weight_pet * pet_score
                )

                # Elevate PET sequential crossing conflict if temporal separation was tight
                if pet_est is not None and pet_est <= self.config.pet_critical_sec and (ped_in_z or veh_in_z):
                    raw_score = max(raw_score, 0.45 + 0.30 * pet_score)

                # Two-wheeler awareness modifier (motorcycles & bicycles at crossings)
                is_two_wheeler = veh.category == "two_wheeler"
                if is_two_wheeler and raw_score > 0.20:
                    raw_score = min(1.0, raw_score * self.config.two_wheeler_modifier)

                # Enforce sufficient trajectory history before escalating movement-based risk
                min_pts = max(1, int(self.config.min_track_points))
                ped_hist_ok = len(ped.history) >= min_pts
                veh_hist_ok = len(veh.history) >= min_pts
                has_sufficient_history = ped_hist_ok and veh_hist_ok

                # Scientific safeguard: NEVER trigger MEDIUM/HIGH risk when diverging,
                # lacking sufficient trajectory history, or from proximity alone
                has_kinetic_or_zone_conflict = (
                    has_sufficient_history
                    and not is_diverging
                    and (
                        converges
                        or (ped_in_z and veh_appr and closing_speed > 0.0)
                        or (pet_est is not None and pet_est <= self.config.pet_critical_sec)
                    )
                )
                if not has_sufficient_history:
                    ttc_est = None
                    ttc_reliable = False
                    converges = False
                if not has_kinetic_or_zone_conflict:
                    raw_score = min(raw_score, max(0.0, self.config.medium_score_threshold - 0.05))

                raw_score = float(np.clip(raw_score, 0.0, 1.0))

                pair_key = (ped.track_id, veh.track_id)
                win = max(1, int(self.config.smoothing_window))
                if pair_key not in self._pair_score_history or self._pair_score_history[pair_key].maxlen != win:
                    prev = list(self._pair_score_history.get(pair_key, []))[-win:]
                    self._pair_score_history[pair_key] = deque(prev, maxlen=win)
                self._pair_score_history[pair_key].append(raw_score)
                smoothed_score = float(np.mean(self._pair_score_history[pair_key]))
                risk_level = self._classify_level(smoothed_score)

                # Cooldown check for event logging
                should_log = False
                if risk_level in ("MEDIUM", "HIGH"):
                    last_alert = self._pair_last_alert_ts.get(pair_key, -1e9)
                    if (timestamp_sec - last_alert) >= self.config.alert_cooldown_sec:
                        should_log = True
                        self._pair_last_alert_ts[pair_key] = timestamp_sec

                conflict_px = (
                    int(round(conflict_norm[0] * w)),
                    int(round(conflict_norm[1] * h)),
                )

                explanation = self._build_explanation(
                    ped=ped,
                    veh=veh,
                    risk_level=risk_level,
                    smoothed_score=smoothed_score,
                    norm_dist=norm_dist,
                    closing_speed=closing_speed,
                    ttc_est=ttc_est,
                    pet_est=pet_est,
                    ped_in_z=ped_in_z,
                    veh_in_z=veh_in_z,
                    veh_appr=veh_appr,
                    converges=converges,
                    has_sufficient_history=has_sufficient_history,
                    min_track_points=min_pts,
                )

                assessment = PairConflictAssessment(
                    pedestrian_id=ped.track_id,
                    vehicle_id=veh.track_id,
                    vehicle_class=veh.class_name,
                    is_two_wheeler=is_two_wheeler,
                    raw_score=raw_score,
                    smoothed_score=smoothed_score,
                    risk_level=risk_level,
                    norm_distance=norm_dist,
                    pixel_distance=px_dist,
                    closing_speed_norm=closing_speed,
                    ttc_est_sec=ttc_est,
                    ttc_reliable=ttc_reliable,
                    pet_est_sec=pet_est,
                    ped_in_zone=ped_in_z,
                    veh_in_zone=veh_in_z,
                    veh_approaching_zone=veh_appr,
                    trajectories_converge=converges,
                    conflict_point_norm=conflict_norm,
                    conflict_point_px=conflict_px,
                    explanation=explanation,
                    should_log_event=should_log,
                )
                assessments.append(assessment)
                if should_log:
                    loggable_events.append(assessment)

        # Check sequential PET conflicts where pedestrian exited frame before vehicle entered zone (Scenario 5)
        if not assessments and vehicles:
            for veh in vehicles:
                if not veh_zone_flags.get(veh.track_id, False):
                    continue
                for tid, zv in self._zone_visits.items():
                    if zv.role != "pedestrian":
                        continue
                    pet_dt = abs(timestamp_sec - zv.last_ts)
                    if pet_dt <= self.config.pet_critical_sec and pet_dt > 0.0:
                        pet_score = float(np.clip(1.0 - (pet_dt / max(0.2, self.config.pet_critical_sec)), 0.45, 0.90))
                        if veh.category == "two_wheeler":
                            pet_score = min(1.0, pet_score * self.config.two_wheeler_modifier)
                        risk_level = self._classify_level(max(pet_score, self.config.medium_score_threshold))
                        pair_key = (tid, veh.track_id)
                        last_alert = self._pair_last_alert_ts.get(pair_key, -1e9)
                        should_log = (timestamp_sec - last_alert) >= self.config.alert_cooldown_sec
                        if should_log:
                            self._pair_last_alert_ts[pair_key] = timestamp_sec
                        c_norm = crossing_zone.centroid_normalized()
                        c_px = (int(round(c_norm[0] * w)), int(round(c_norm[1] * h)))
                        assessment = PairConflictAssessment(
                            pedestrian_id=tid,
                            vehicle_id=veh.track_id,
                            vehicle_class=veh.class_name,
                            is_two_wheeler=(veh.category == "two_wheeler"),
                            raw_score=pet_score,
                            smoothed_score=pet_score,
                            risk_level=risk_level,
                            norm_distance=0.0,
                            pixel_distance=0.0,
                            closing_speed_norm=veh.speed_norm,
                            ttc_est_sec=None,
                            ttc_reliable=False,
                            pet_est_sec=pet_dt,
                            ped_in_zone=False,
                            veh_in_zone=True,
                            veh_approaching_zone=True,
                            trajectories_converge=True,
                            conflict_point_norm=c_norm,
                            conflict_point_px=c_px,
                            explanation=(
                                f"{risk_level} (PET): {veh.class_name.title()} #{veh.track_id} entered the crossing zone "
                                f"{pet_dt:.2f}s after Pedestrian #{tid} occupied the same area (insufficient temporal separation)."
                            ),
                            should_log_event=should_log,
                        )
                        assessments.append(assessment)
                        if should_log:
                            loggable_events.append(assessment)

        assessments.sort(key=lambda a: a.smoothed_score, reverse=True)
        highest_pair = assessments[0] if assessments else None
        frame_raw_max = highest_pair.raw_score if highest_pair else 0.0
        self._global_score_history.append(frame_raw_max)
        overall_score = highest_pair.smoothed_score if highest_pair else float(np.mean(self._global_score_history))
        overall_level = self._classify_level(overall_score)

        if highest_pair is not None:
            summary_exp = highest_pair.explanation
        elif len(pedestrians) == 0 and len(vehicles) > 0:
            summary_exp = "LOW RISK: Vehicle(s) detected, but no pedestrian is present near the crossing."
        elif len(pedestrians) > 0 and len(vehicles) == 0:
            summary_exp = "LOW RISK: Pedestrian(s) detected, but no approaching vehicle conflict detected."
        elif len(tracks) == 0:
            summary_exp = "LOW RISK: No pedestrians or vehicles detected in current frame."
        else:
            summary_exp = "LOW RISK: No converging pedestrian-vehicle crossing conflict predicted."

        return FrameRiskResult(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            overall_score=overall_score,
            overall_risk_level=overall_level,
            pedestrians_in_zone=pedestrians_in_zone,
            vehicles_approaching_zone=vehicles_approaching_zone,
            active_assessments=assessments,
            highest_risk_pair=highest_pair,
            loggable_events=loggable_events,
            summary_explanation=summary_exp,
        )

    @staticmethod
    def _build_explanation(
        ped: TrackedObject,
        veh: TrackedObject,
        risk_level: str,
        smoothed_score: float,
        norm_dist: float,
        closing_speed: float,
        ttc_est: Optional[float],
        pet_est: Optional[float],
        ped_in_z: bool,
        veh_in_z: bool,
        veh_appr: bool,
        converges: bool,
        has_sufficient_history: bool = True,
        min_track_points: int = 3,
    ) -> str:
        """Create a transparent, human-readable explanation for every risk outcome."""
        parts = [
            f"{risk_level} RISK (score {smoothed_score:.2f}):",
            f"Pedestrian #{ped.track_id} ({ped.direction_label}) & {veh.class_name.title()} #{veh.track_id} ({veh.direction_label}).",
        ]
        if not ped.is_active or not veh.is_active:
            parts.append("Coasted across brief detection loss.")
        if not has_sufficient_history:
            parts.append(
                f"Insufficient trajectory history (Ped {len(ped.history)}/{min_track_points}, "
                f"{veh.class_name.title()} {len(veh.history)}/{min_track_points} pts); holding LOW risk."
            )
            parts.append(f"Image-space separation: {norm_dist:.2f} diag.")
            return " ".join(parts)

        if ped_in_z and veh_appr:
            parts.append("Pedestrian is inside the crossing zone while vehicle is approaching/entering.")
        elif ped_in_z:
            parts.append("Pedestrian is inside the crossing zone.")
        elif veh_appr or veh_in_z:
            parts.append("Vehicle trajectory is approaching/inside the crossing zone.")

        if converges and ttc_est is not None:
            parts.append(f"Converging trajectories; image-space TTC estimate: {ttc_est:.2f}s.")
        elif pet_est is not None:
            parts.append(f"Sequential zone occupancy; image-space PET estimate: {pet_est:.2f}s.")
        elif closing_speed <= 0:
            parts.append("Objects are stationary or moving apart (no converging collision course).")
        else:
            parts.append("Trajectories do not strongly intersect within forecast horizon.")

        parts.append(f"Image-space separation: {norm_dist:.2f} diag.")
        return " ".join(parts)

    @staticmethod
    def draw_conflict_overlays(
        frame: np.ndarray,
        risk_result: FrameRiskResult,
        tracks: List[TrackedObject],
    ) -> np.ndarray:
        """Draw conflict prediction vectors and conflict point markers for MEDIUM/HIGH pairs."""
        annotated = frame.copy()
        track_map = {t.track_id: t for t in tracks}

        for assessment in risk_result.active_assessments:
            if assessment.risk_level == "LOW":
                continue
            ped = track_map.get(assessment.pedestrian_id)
            veh = track_map.get(assessment.vehicle_id)
            color = BGR_COLORS.get(assessment.risk_level, (0, 165, 255))

            if ped is not None and veh is not None:
                p_pt = (int(round(ped.foot_px[0])), int(round(ped.foot_px[1])))
                v_pt = (int(round(veh.foot_px[0])), int(round(veh.foot_px[1])))
                cv2.line(annotated, p_pt, v_pt, color, 2, cv2.LINE_AA)

            cx, cy = assessment.conflict_point_px
            cv2.circle(annotated, (cx, cy), 10, color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)
            tag = f"{assessment.risk_level} ({assessment.smoothed_score:.2f})"
            if assessment.ttc_est_sec is not None:
                tag += f" TTC~{assessment.ttc_est_sec:.1f}s"
            cv2.putText(
                annotated,
                tag,
                (cx + 12, max(20, cy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated
