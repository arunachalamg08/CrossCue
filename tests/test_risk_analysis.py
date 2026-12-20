"""Tests for Crossing Zone, Risk Analysis, Warning Beacon, and Scenarios 1-5."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from config import RiskConfig
from modules.crossing_zone import CrossingZone, rectangle_to_polygon
from modules.database import DatabaseManager
from modules.risk_analysis import ConflictRiskEngine
from modules.tracking import TrackPoint, TrackedObject
from modules.warning_system import VirtualWarningBeacon


def _make_track(
    track_id: int,
    class_id: int,
    class_name: str,
    category: str,
    is_motorized: bool,
    norm_x: float,
    norm_y: float,
    vx_norm: float,
    vy_norm: float,
    frame_w: int = 640,
    frame_h: int = 360,
    history_len: int = 4,
    frame_idx: int = 10,
    timestamp_sec: float = 2.0,
) -> TrackedObject:
    foot_x = norm_x * frame_w
    foot_y = norm_y * frame_h
    bw, bh = (30.0, 70.0) if category == "pedestrian" else (60.0, 50.0)
    bbox = (foot_x - bw * 0.5, foot_y - bh, foot_x + bw * 0.5, foot_y)
    speed = (vx_norm ** 2 + vy_norm ** 2) ** 0.5
    hist = deque(maxlen=30)
    dt_step = 0.1
    for i in range(max(0, history_len)):
        back_steps = (history_len - 1) - i
        t_i = max(0.0, timestamp_sec - back_steps * dt_step)
        f_i = max(1, frame_idx - back_steps)
        nx_i = norm_x - vx_norm * (back_steps * dt_step)
        ny_i = norm_y - vy_norm * (back_steps * dt_step)
        fx_i = nx_i * frame_w
        fy_i = ny_i * frame_h
        cy_i = fy_i - bh * 0.5
        hist.append(
            TrackPoint(
                frame_idx=f_i,
                timestamp_sec=t_i,
                cx_px=fx_i,
                cy_px=cy_i,
                foot_x_px=fx_i,
                foot_y_px=fy_i,
                norm_cx=nx_i,
                norm_cy=cy_i / frame_h,
                norm_foot_x=nx_i,
                norm_foot_y=ny_i,
            )
        )
    return TrackedObject(
        track_id=track_id,
        class_id=class_id,
        class_name=class_name,
        category=category,
        is_motorized=is_motorized,
        confidence=0.9,
        bbox_xyxy=bbox,
        center_px=(foot_x, foot_y - bh * 0.5),
        foot_px=(foot_x, foot_y),
        norm_center=(norm_x, norm_y - (bh * 0.5) / frame_h),
        norm_foot=(norm_x, norm_y),
        velocity_norm=(vx_norm, vy_norm),
        velocity_px=(vx_norm * frame_w, vy_norm * frame_h),
        speed_norm=speed,
        direction_label="Moving" if speed > 0.015 else "Stationary",
        history=hist,
        last_seen_frame=frame_idx,
        last_seen_ts=timestamp_sec,
    )


def test_crossing_zone_geometry_and_entry():
    zone = CrossingZone(points=rectangle_to_polygon(0.30, 0.45, 0.70, 0.85))
    assert zone.contains_normalized_point((0.50, 0.65)) is True
    assert zone.contains_normalized_point((0.10, 0.20)) is False

    # Pedestrian foot inside zone
    ped_in = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.65, 0.0, 0.05)
    assert zone.bbox_enters_zone(ped_in.bbox_xyxy, (360, 640, 3)) is True

    # Motorcycle approaching zone from left
    appr, t_zone = zone.is_trajectory_approaching((0.12, 0.65), (0.18, 0.0), horizon_sec=4.0)
    assert appr is True
    assert t_zone is not None and t_zone < 2.0


def test_scenario_1_pedestrian_absent_motorcycle_approaching():
    """SCENARIO 1: Pedestrian absent, motorcycle approaching -> No conflict warning."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1))
    beacon = VirtualWarningBeacon(mute=True)

    moto = _make_track(10, 3, "motorcycle", "two_wheeler", True, 0.15, 0.65, 0.20, 0.0)
    res = engine.analyze_frame([moto], zone, (360, 640, 3), frame_idx=1, timestamp_sec=1.0)
    warn = beacon.update(res, allow_audio=False)

    assert res.overall_risk_level == "LOW"
    assert res.active_assessments == []
    assert warn is None
    assert beacon.is_active is False


def test_scenario_2_pedestrian_present_motorcycle_absent():
    """SCENARIO 2: Pedestrian present, motorcycle absent -> No conflict warning."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1))
    beacon = VirtualWarningBeacon(mute=True)

    ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.65, 0.0, 0.05)
    res = engine.analyze_frame([ped], zone, (360, 640, 3), frame_idx=1, timestamp_sec=1.0)
    warn = beacon.update(res, allow_audio=False)

    assert res.overall_risk_level == "LOW"
    assert res.active_assessments == []
    assert warn is None
    assert beacon.is_active is False


def test_scenario_3_moving_away_from_each_other():
    """SCENARIO 3: Pedestrian and motorcycle close but moving away -> No high-risk warning."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1))
    beacon = VirtualWarningBeacon(mute=True)

    ped = _make_track(1, 0, "person", "pedestrian", False, 0.45, 0.65, -0.06, 0.0)
    moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.55, 0.65, 0.18, 0.0)
    res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=1, timestamp_sec=1.0)
    beacon.update(res, allow_audio=False)

    assert res.overall_risk_level != "HIGH"
    assert res.overall_risk_level == "LOW"


def test_scenario_4_approaching_shared_crossing_conflict_area():
    """SCENARIO 4: Pedestrian & motorcycle converging on crossing zone -> HIGH risk & warning."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1, alert_cooldown_sec=2.0))
    beacon = VirtualWarningBeacon(cooldown_sec=2.0, mute=True)

    # Pedestrian inside crossing zone moving vertically across road
    ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.60, 0.0, 0.06)
    # Motorcycle approaching crossing zone rapidly from left toward (0.50, 0.65)
    moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.25, 0.66, 0.22, 0.0)

    res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=10, timestamp_sec=2.0)
    warn = beacon.update(res, allow_audio=False)

    assert res.overall_risk_level == "HIGH"
    assert res.highest_risk_pair is not None
    assert res.highest_risk_pair.ttc_est_sec is not None
    assert res.highest_risk_pair.ttc_est_sec < 2.0
    assert len(res.loggable_events) == 1
    assert warn is not None
    assert beacon.is_active is True
    assert beacon.current_level == "HIGH"
    assert "RED" == beacon.state_info["color_name"]


def test_scenario_5_insufficient_temporal_separation_pet():
    """SCENARIO 5: Pedestrian & motorcycle pass same crossing area sequentially with tight PET."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1, pet_critical_sec=2.5))
    beacon = VirtualWarningBeacon(mute=True)

    # Step 1 (t=1.0s): Pedestrian is inside crossing zone
    ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.65, 0.0, 0.08)
    engine.analyze_frame([ped], zone, (360, 640, 3), frame_idx=10, timestamp_sec=1.0)

    # Step 2 (t=2.1s): Pedestrian just exited, motorcycle enters same crossing zone 1.1s later
    moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.50, 0.65, 0.20, 0.0)
    res2 = engine.analyze_frame([moto], zone, (360, 640, 3), frame_idx=35, timestamp_sec=2.1)
    warn = beacon.update(res2, allow_audio=False)

    assert res2.overall_risk_level in ("MEDIUM", "HIGH")
    assert len(res2.loggable_events) == 1
    assert res2.loggable_events[0].pet_est_sec is not None
    assert res2.loggable_events[0].pet_est_sec <= 2.5
    assert warn is not None


def test_stationary_proximity_alone_never_triggers_high_risk():
    """Stationary pedestrian & parked motorcycle nearby must not trigger HIGH risk."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1))
    ped = _make_track(1, 0, "person", "pedestrian", False, 0.12, 0.30, 0.0, 0.0)
    moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.18, 0.30, 0.0, 0.0)
    res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=1, timestamp_sec=1.0)
    assert res.overall_risk_level == "LOW"


def test_insufficient_trajectory_history_suppressed():
    """Tracks with fewer than min_track_points must stay LOW until motion history stabilizes."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1, min_track_points=3))
    ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.60, 0.0, 0.06, history_len=1)
    moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.25, 0.66, 0.22, 0.0, history_len=2)
    res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=2, timestamp_sec=0.2)

    assert res.overall_risk_level == "LOW"
    assert res.highest_risk_pair is not None
    assert "Insufficient trajectory history" in res.highest_risk_pair.explanation


def test_temporary_detection_loss_coasting_and_temporal_smoothing():
    """Brief 1-2 frame detection dropout coasts risk smoothly without beacon flicker."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=3, min_track_points=3, alert_cooldown_sec=3.0))
    beacon = VirtualWarningBeacon(cooldown_sec=3.0, mute=True)

    # 3 frames of converging pedestrian + motorcycle -> smoothed HIGH & RED beacon
    for idx in range(1, 4):
        t = idx * 0.1
        ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.60, 0.0, 0.06, frame_idx=idx, timestamp_sec=t)
        moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.28 + 0.01 * idx, 0.66, 0.22, 0.0, frame_idx=idx, timestamp_sec=t)
        res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=idx, timestamp_sec=t)
        beacon.update(res, allow_audio=False)

    assert res.overall_risk_level == "HIGH"
    assert beacon.current_level == "HIGH"

    # Frame 4: pedestrian temporarily lost for 1 frame (only motorcycle returned)
    moto4 = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.32, 0.66, 0.22, 0.0, frame_idx=4, timestamp_sec=0.4)
    res_lost = engine.analyze_frame([moto4], zone, (360, 640, 3), frame_idx=4, timestamp_sec=0.4)
    beacon.update(res_lost, allow_audio=False)

    assert res_lost.overall_risk_level in ("MEDIUM", "HIGH")
    assert res_lost.highest_risk_pair is not None
    assert "brief detection loss" in res_lost.highest_risk_pair.explanation
    assert beacon.is_active is True

    # After extended absence (>3 frames) and past the 2.5s PET window, risk returns to LOW/GREEN
    for i, idx in enumerate(range(5, 11)):
        t = 3.0 + i * 0.2
        moto_later = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.65, 0.66, 0.22, 0.0, frame_idx=idx, timestamp_sec=t)
        res_later = engine.analyze_frame([moto_later], zone, (360, 640, 3), frame_idx=idx, timestamp_sec=t)
        beacon.update(res_later, allow_audio=False)

    assert res_later.overall_risk_level == "LOW"
    assert beacon.is_active is False
    assert beacon.state_info["color_name"] == "GREEN"


def test_cooldown_and_duplicate_prevention_with_sqlite(tmp_path: Path):
    """Continuous conflict frames respect alert_cooldown_sec and prevent duplicate DB events."""
    zone = CrossingZone()
    engine = ConflictRiskEngine(RiskConfig(smoothing_window=1, alert_cooldown_sec=4.0))
    beacon = VirtualWarningBeacon(cooldown_sec=4.0, mute=True)
    db = DatabaseManager(db_path=tmp_path / "cooldown_test.db")

    # 5 rapid frames within 1 second -> only 1 event should be logged
    for idx in range(1, 6):
        t = idx * 0.2
        ped = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.60, 0.0, 0.06, frame_idx=idx, timestamp_sec=t)
        moto = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.28, 0.66, 0.22, 0.0, frame_idx=idx, timestamp_sec=t)
        res = engine.analyze_frame([ped, moto], zone, (360, 640, 3), frame_idx=idx, timestamp_sec=t)
        beacon.update(res, allow_audio=False)
        for ev in res.loggable_events:
            db.log_event(
                video_source="Camera #0",
                frame_idx=idx,
                video_time_sec=t,
                pedestrian_track_id=ev.pedestrian_id,
                vehicle_track_id=ev.vehicle_id,
                vehicle_class=ev.vehicle_class,
                risk_level=ev.risk_level,
                risk_score=ev.smoothed_score,
                estimated_ttc_sec=ev.ttc_est_sec,
                estimated_pet_sec=ev.pet_est_sec,
                conflict_location_norm=ev.conflict_point_norm,
                conflict_location_px=ev.conflict_point_px,
                warning_activated=beacon.is_active,
                explanation=ev.explanation,
            )

    assert db.get_summary_counts()["total_events"] == 1
    assert beacon.total_activations == 1

    # Frame after cooldown (t=5.5s) -> logs second distinct event
    ped_after = _make_track(1, 0, "person", "pedestrian", False, 0.50, 0.60, 0.0, 0.06, frame_idx=50, timestamp_sec=5.5)
    moto_after = _make_track(2, 3, "motorcycle", "two_wheeler", True, 0.28, 0.66, 0.22, 0.0, frame_idx=50, timestamp_sec=5.5)
    res_after = engine.analyze_frame([ped_after, moto_after], zone, (360, 640, 3), frame_idx=50, timestamp_sec=5.5)
    beacon.update(res_after, allow_audio=False)
    for ev in res_after.loggable_events:
        db.log_event(
            video_source="Camera #0",
            frame_idx=50,
            video_time_sec=5.5,
            pedestrian_track_id=ev.pedestrian_id,
            vehicle_track_id=ev.vehicle_id,
            vehicle_class=ev.vehicle_class,
            risk_level=ev.risk_level,
            risk_score=ev.smoothed_score,
            estimated_ttc_sec=ev.ttc_est_sec,
            estimated_pet_sec=ev.pet_est_sec,
            conflict_location_norm=ev.conflict_point_norm,
            conflict_location_px=ev.conflict_point_px,
            warning_activated=beacon.is_active,
            explanation=ev.explanation,
        )

    assert db.get_summary_counts()["total_events"] == 2
