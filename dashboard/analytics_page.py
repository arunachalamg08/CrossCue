"""Safety Analytics Dashboard Page for CrossCue."""

from __future__ import annotations

from datetime import date, timedelta

import cv2
import streamlit as st

from dashboard.styles import render_kpi_card
from modules.analytics import (
    build_activity_chart,
    build_crossing_zone_activity_chart,
    build_hotspot_chart,
    build_risk_timeline_chart,
    build_severity_distribution_chart,
    build_warning_event_timeline_chart,
    generate_analysis_report_md,
)


def render_safety_analytics() -> None:
    """Render interactive Plotly analytics, hotspot maps, event table, and report exports."""
    metrics = st.session_state.session_metrics
    db = st.session_state.db
    zone = st.session_state.crossing_zone
    detector = st.session_state.detector
    video_mgr = st.session_state.video_manager

    st.info(
        "**Scientific Clarity:** Metrics below distinguish **observed detections** (YOLO + ByteTrack) "
        "from **predicted crossing conflicts** (heuristic image-space risk events stored in SQLite). "
        "Predicted events are **never** labeled as actual collisions or accidents."
    )

    with st.expander("Filter Persisted Database Analytics (Date & Severity)", expanded=False):
        fa, fb, fc = st.columns(3)
        with fa:
            use_dates = st.checkbox("Filter by Date Range", value=False, key="ana_date_chk")
            if use_dates:
                d_start = st.date_input("Start Date", value=date.today() - timedelta(days=7), key="ana_d_start")
                d_end = st.date_input("End Date", value=date.today(), key="ana_d_end")
                start_str = d_start.isoformat()
                end_str = d_end.isoformat()
            else:
                start_str = None
                end_str = None
        with fb:
            sev_sel = st.multiselect(
                "Risk Severity",
                options=["HIGH", "MEDIUM"],
                default=["HIGH", "MEDIUM"],
                key="ana_sev_sel",
            )
        with fc:
            srcs = ["All"] + db.list_video_sources()
            src_sel = st.selectbox("Camera / Video Source", options=srcs, index=0, key="ana_src_sel")

    events_df = db.query_events(
        start_date=start_str,
        end_date=end_str,
        risk_levels=sev_sel or None,
        video_source=src_sel,
        limit=1000,
    )
    db_counts = db.get_summary_counts()
    timeline_df = metrics.to_dataframe()

    # Top KPI row (Session + SQLite DB counts)
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_kpi_card("Analyzed Frames (Session)", str(metrics.total_analyzed_frames), "Observed live/video frames")
    with r1c2:
        render_kpi_card("Unique Pedestrians", str(metrics.unique_pedestrians), "Tracked person IDs")
    with r1c3:
        render_kpi_card("Unique Motorcycles", str(metrics.unique_motorcycles), "Two-wheeler riders", accent_hex="#F59E0B")
    with r1c4:
        render_kpi_card("Total Stored Events (DB)", str(db_counts["total_events"]), "Persisted in SQLite")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        render_kpi_card("Low-Risk Frames (Session)", str(metrics.low_risk_frames), "Normal crossing state", accent_hex="#22C55E")
    with r2c2:
        render_kpi_card("Medium-Risk Events (DB)", str(db_counts["medium_events"]), "Persisted caution events", accent_hex="#F59E0B")
    with r2c3:
        render_kpi_card("High-Risk Events (DB)", str(db_counts["high_events"]), "Persisted critical conflicts", accent_hex="#EF4444")
    with r2c4:
        render_kpi_card("DB Warnings Activated", str(db_counts["warnings_activated"]), "Persisted beacon alerts", accent_hex="#EF4444")

    # Charts Row 1: Persisted DB Warning Timeline & DB Risk Distribution
    c_db_tl, c_db_dist = st.columns([1.45, 1.0])
    with c_db_tl:
        st.plotly_chart(build_warning_event_timeline_chart(events_df), use_container_width=True)
    with c_db_dist:
        f_med = int((events_df["risk_level"] == "MEDIUM").sum()) if not events_df.empty else 0
        f_high = int((events_df["risk_level"] == "HIGH").sum()) if not events_df.empty else 0
        low_val = metrics.low_risk_frames if (not use_dates and src_sel == "All") else 0
        st.plotly_chart(
            build_severity_distribution_chart(
                low_val,
                f_med,
                f_high,
                title="Risk Severity Distribution (SQLite + Session)",
            ),
            use_container_width=True,
        )

    # Charts Row 2: Session Risk Timeline & Crossing Zone Activity
    c_left, c_zone = st.columns(2)
    with c_left:
        st.plotly_chart(build_risk_timeline_chart(timeline_df, events_df), use_container_width=True)
    with c_zone:
        st.plotly_chart(build_crossing_zone_activity_chart(timeline_df), use_container_width=True)

    # Charts Row 3: Road-User Activity
    st.plotly_chart(build_activity_chart(timeline_df), use_container_width=True)

    # Hotspot visualization in image space
    ref_rgb = None
    if st.session_state.last_raw_frame_bgr is not None:
        ref_rgb = cv2.cvtColor(st.session_state.last_raw_frame_bgr, cv2.COLOR_BGR2RGB)
    st.plotly_chart(build_hotspot_chart(events_df, zone, reference_frame_rgb=ref_rgb), use_container_width=True)

    # Exports & Event Table
    st.subheader("Export Data & Reports")
    source_label = video_mgr.metadata.source_name if (video_mgr.is_open and video_mgr.metadata) else "All / Session"
    report_md = generate_analysis_report_md(
        metrics=metrics,
        events_df=events_df,
        video_source=source_label,
        model_name=detector.model_name,
        device=detector.device,
    )
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Conflict Events (CSV)",
            data=db.dataframe_to_csv_bytes(events_df),
            file_name="crosscue_conflict_events.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "Download Frame Telemetry (CSV)",
            data=timeline_df.to_csv(index=False).encode("utf-8"),
            file_name="crosscue_frame_telemetry.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with e3:
        st.download_button(
            "Download Safety Report (Markdown)",
            data=report_md.encode("utf-8"),
            file_name="crosscue_safety_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.subheader("Logged Predicted Conflict Events")
    if events_df.empty:
        st.info("No MEDIUM or HIGH predicted conflict events have been logged to SQLite yet.")
    else:
        st.dataframe(events_df, use_container_width=True, hide_index=True)
