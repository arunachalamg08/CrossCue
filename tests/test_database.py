"""Tests for SQLite Event Database, Filtering, Deduplication, CSV Export, and Analytics."""

from __future__ import annotations

from pathlib import Path

from modules.analytics import (
    SessionMetrics,
    build_hotspot_chart,
    build_risk_timeline_chart,
    build_severity_distribution_chart,
    build_warning_event_timeline_chart,
    generate_analysis_report_md,
)
from modules.crossing_zone import CrossingZone
from modules.database import DatabaseManager
from modules.detection import DetectionSummary
from modules.risk_analysis import FrameRiskResult


def test_database_logging_deduplication_filtering_and_csv(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "test_events.db")

    # Insert HIGH motorcycle conflict event
    id1 = db.log_event(
        video_source="market_road.mp4",
        frame_idx=42,
        video_time_sec=3.5,
        pedestrian_track_id=1,
        vehicle_track_id=7,
        vehicle_class="motorcycle",
        risk_level="HIGH",
        risk_score=0.84,
        estimated_ttc_sec=1.2,
        estimated_pet_sec=None,
        conflict_location_norm=(0.52, 0.68),
        conflict_location_px=(332, 244),
        warning_activated=True,
        explanation="Converging trajectories inside crossing zone.",
        timestamp_iso="2026-12-18 10:15:00",
    )
    assert id1 is not None

    # Duplicate frame/window event should be deduplicated
    dup_id = db.log_event(
        video_source="market_road.mp4",
        frame_idx=42,
        video_time_sec=3.5,
        pedestrian_track_id=1,
        vehicle_track_id=7,
        vehicle_class="motorcycle",
        risk_level="HIGH",
        risk_score=0.84,
        estimated_ttc_sec=1.2,
        estimated_pet_sec=None,
        conflict_location_norm=(0.52, 0.68),
        conflict_location_px=(332, 244),
        warning_activated=True,
        explanation="Duplicate frame event.",
        timestamp_iso="2026-12-18 10:15:00",
    )
    assert dup_id is None

    # Second distinct event (MEDIUM car)
    id2 = db.log_event(
        video_source="bus_stop.avi",
        frame_idx=90,
        video_time_sec=8.2,
        pedestrian_track_id=3,
        vehicle_track_id=9,
        vehicle_class="car",
        risk_level="MEDIUM",
        risk_score=0.55,
        estimated_ttc_sec=3.1,
        estimated_pet_sec=1.8,
        conflict_location_norm=(0.40, 0.60),
        conflict_location_px=(256, 216),
        warning_activated=True,
        explanation="Approaching crossing zone with moderate TTC.",
        timestamp_iso="2026-12-18 11:00:00",
    )
    assert id2 is not None

    counts = db.get_summary_counts()
    assert counts["total_events"] == 2
    assert counts["high_events"] == 1
    assert counts["medium_events"] == 1

    # Filter by severity & vehicle class
    moto_high = db.query_events(risk_levels=["HIGH"], vehicle_classes=["motorcycle"])
    assert len(moto_high) == 1
    assert moto_high.iloc[0]["vehicle_class"] == "motorcycle"

    # CSV export
    csv_bytes = db.dataframe_to_csv_bytes(db.query_events())
    csv_text = csv_bytes.decode("utf-8")
    assert "motorcycle" in csv_text
    assert "market_road.mp4" in csv_text


def test_analytics_charts_and_markdown_report(tmp_path: Path):
    db = DatabaseManager(db_path=tmp_path / "analytics_test.db")
    db.log_event(
        video_source="sample.mp4",
        frame_idx=15,
        video_time_sec=1.25,
        pedestrian_track_id=2,
        vehicle_track_id=5,
        vehicle_class="motorcycle",
        risk_level="HIGH",
        risk_score=0.81,
        estimated_ttc_sec=1.35,
        estimated_pet_sec=None,
        conflict_location_norm=(0.50, 0.65),
        conflict_location_px=(320, 234),
        warning_activated=True,
        explanation="Motorcycle approaching crossing zone.",
    )
    events_df = db.query_events()

    metrics = SessionMetrics()
    rr = FrameRiskResult(
        frame_idx=15,
        timestamp_sec=1.25,
        overall_score=0.81,
        overall_risk_level="HIGH",
        pedestrians_in_zone=1,
        vehicles_approaching_zone=1,
        active_assessments=[],
        highest_risk_pair=None,
        loggable_events=[],
        summary_explanation="Test conflict.",
    )
    metrics.record_frame(
        det_summary=DetectionSummary(total_objects=2, pedestrians=1, motorcycles=1, motorized_vehicles=1, total_vehicles=1),
        risk_result=rr,
        unique_pedestrians=1,
        unique_motorcycles=1,
        unique_vehicles=1,
        warning_activated_count=1,
        logged_events_count_by_level={"HIGH": 1},
    )

    tl_df = metrics.to_dataframe()
    assert len(tl_df) == 1
    fig_tl = build_risk_timeline_chart(tl_df, events_df)
    fig_hs = build_hotspot_chart(events_df, CrossingZone())
    assert len(fig_tl.data) >= 1
    assert len(fig_hs.data) >= 1

    report_md = generate_analysis_report_md(metrics, events_df, "sample.mp4", "yolo11n.onnx", "cpu")
    assert "predicted crossing-conflict risk events" in report_md
    assert "not** confirmed traffic accidents" in report_md or "not confirmed traffic accidents" in report_md


def test_qualifying_events_date_filter_and_restart_persistence(tmp_path: Path):
    """Non-qualifying LOW events are ignored; MEDIUM/HIGH events persist across restarts and drive analytics."""
    db_file = tmp_path / "restart_persist.db"
    db1 = DatabaseManager(db_path=db_file)

    # Non-qualifying LOW event must NOT be stored
    low_id = db1.log_event(
        video_source="Camera #0",
        frame_idx=5,
        video_time_sec=0.5,
        pedestrian_track_id=1,
        vehicle_track_id=2,
        vehicle_class="motorcycle",
        risk_level="LOW",
        risk_score=0.18,
        estimated_ttc_sec=None,
        estimated_pet_sec=None,
        conflict_location_norm=(0.5, 0.6),
        conflict_location_px=(320, 216),
        warning_activated=False,
        explanation="Low risk condition.",
        timestamp_iso="2026-12-19 09:00:00",
    )
    assert low_id is None

    id_med = db1.log_event(
        video_source="Camera #1",
        frame_idx=22,
        video_time_sec=1.8,
        pedestrian_track_id=4,
        vehicle_track_id=8,
        vehicle_class="motorcycle",
        risk_level="MEDIUM",
        risk_score=0.58,
        estimated_ttc_sec=2.9,
        estimated_pet_sec=None,
        conflict_location_norm=(0.48, 0.62),
        conflict_location_px=(307, 223),
        warning_activated=True,
        explanation="Motorcycle approaching crossing zone.",
        timestamp_iso="2026-12-19 14:10:00",
    )
    id_high = db1.log_event(
        video_source="Camera #1",
        frame_idx=80,
        video_time_sec=6.4,
        pedestrian_track_id=4,
        vehicle_track_id=11,
        vehicle_class="motorcycle",
        risk_level="HIGH",
        risk_score=0.87,
        estimated_ttc_sec=1.15,
        estimated_pet_sec=0.4,
        conflict_location_norm=(0.51, 0.66),
        conflict_location_px=(326, 237),
        warning_activated=True,
        explanation="Converging trajectories with tight TTC.",
        timestamp_iso="2026-12-20 10:25:00",
    )
    assert id_med is not None and id_high is not None
    del db1

    # Simulate application restart with fresh DatabaseManager & empty SessionMetrics
    db_restarted = DatabaseManager(db_path=db_file)
    counts = db_restarted.get_summary_counts()
    assert counts["total_events"] == 2
    assert counts["low_events"] == 0
    assert counts["medium_events"] == 1
    assert counts["high_events"] == 1
    assert counts["warnings_activated"] == 2

    # Date filtering
    day20 = db_restarted.query_events(start_date="2026-12-20", end_date="2026-12-20")
    assert len(day20) == 1
    assert day20.iloc[0]["risk_level"] == "HIGH"
    assert day20.iloc[0]["pedestrian_track_id"] == 4
    assert day20.iloc[0]["vehicle_track_id"] == 11

    all_events = db_restarted.query_events()
    fig_warn_tl = build_warning_event_timeline_chart(all_events)
    fig_dist = build_severity_distribution_chart(0, counts["medium_events"], counts["high_events"])
    assert len(fig_warn_tl.data) == 2
    assert len(fig_dist.data) == 1
