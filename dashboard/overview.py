"""Overview Dashboard Page for CrossCue."""

from __future__ import annotations

import streamlit as st

from config import HACKATHON_THEME, THEME_COLORS
from dashboard.styles import render_kpi_card, risk_badge_html


def render_overview() -> None:
    """Render the CrossCue Overview page with live system status and metrics."""
    detector = st.session_state.detector
    video_mgr = st.session_state.video_manager
    live_monitor = st.session_state.live_monitor
    snap = live_monitor.get_snapshot()
    beacon = st.session_state.beacon
    metrics = st.session_state.session_metrics
    db = st.session_state.db
    risk_result = st.session_state.last_risk_result

    # Hero overview & hackathon context
    col_intro, col_beacon = st.columns([1.45, 1.0])
    with col_intro:
        st.markdown(
            f"""
            <div class="cc-card">
                <h3 style="margin-top:0; color:#F8FAFC;">Predictive Roadside Safety Intelligence</h3>
                <p style="color:#CBD5E1; line-height:1.6;">
                    <b>CrossCue</b> is a software-only AI safety monitoring prototype built for
                    <b>{HACKATHON_THEME}</b>. Using recorded traffic video or a standard laptop webcam,
                    CrossCue detects pedestrians and approaching vehicles (with focus on motorcycles and
                    two-wheelers), tracks trajectories with ByteTrack, predicts developing crossing conflicts
                    in image space, triggers a virtual roadside warning beacon, and logs events for hotspot analytics.
                </p>
                <div style="display:flex; gap:10px; flex-wrap:wrap; margin-top:10px;">
                    <span class="cc-badge" style="background:#38BDF822; color:#38BDF8; border:1px solid #38BDF8;">CPU-Ready Inference</span>
                    <span class="cc-badge" style="background:#22C55E22; color:#22C55E; border:1px solid #22C55E;">Zero Hardware Required</span>
                    <span class="cc-badge" style="background:#F59E0B22; color:#F59E0B; border:1px solid #F59E0B;">Explainable TTC / PET Risk</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # System & pipeline status row
        s1, s2, s3 = st.columns(3)
        with s1:
            model_ok = detector.is_ready
            render_kpi_card(
                "AI Model Status",
                "READY" if model_ok else "ERROR",
                f"{detector.model_name} ({detector.backend.upper()} / {detector.device.upper()})"
                if model_ok
                else (detector.load_error or "Weights unavailable"),
                accent_hex=THEME_COLORS["LOW"] if model_ok else THEME_COLORS["HIGH"],
            )
        with s2:
            if snap.is_monitoring:
                v_status = "LIVE MONITORING"
                v_sub = f"{snap.source_name} ({snap.source_resolution}) @ {snap.processing_fps:.1f} FPS"
                v_col = THEME_COLORS["LOW"]
            elif video_mgr.is_open and video_mgr.metadata is not None:
                v_status = "CONNECTED"
                v_sub = f"{video_mgr.metadata.source_name} ({video_mgr.metadata.width}x{video_mgr.metadata.height})"
                v_col = THEME_COLORS["LOW"]
            else:
                v_status = "STANDBY"
                v_sub = "Laptop webcam (default), RTSP IP stream, or MP4/AVI/MOV"
                v_col = THEME_COLORS["MEDIUM"]
            render_kpi_card("Camera / Video Status", v_status, v_sub, accent_hex=v_col)
        with s3:
            curr_lvl = risk_result.overall_risk_level if risk_result else beacon.current_level
            curr_score = f"{risk_result.overall_score:.2f}" if risk_result else "0.00"
            render_kpi_card(
                "Current Risk Level",
                curr_lvl,
                f"Latest smoothed risk score: {curr_score}",
                accent_hex=THEME_COLORS.get(curr_lvl, "#38BDF8"),
            )

    with col_beacon:
        st.markdown(beacon.render_html(), unsafe_allow_html=True)
        latest_w = beacon.latest_warning
        if latest_w is not None:
            st.markdown(
                f"""
                <div class="cc-card">
                    <div class="cc-kpi-label">Latest Warning Activation</div>
                    <div style="margin-top:6px;">
                        {risk_badge_html(latest_w.risk_level)}
                        <span style="color:#CBD5E1; font-size:13px; margin-left:8px;">
                            {latest_w.timestamp_iso} (Video @ {latest_w.video_time_sec:.2f}s)
                        </span>
                    </div>
                    <p style="color:#E2E8F0; font-size:13px; margin:8px 0 0 0;">{latest_w.reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="cc-card">
                    <div class="cc-kpi-label">Latest Warning Activation</div>
                    <p style="color:#94A3B8; font-size:13px; margin:8px 0 0 0;">
                        No warning activations triggered yet in this session. Start Live Monitoring or Video Analysis to evaluate traffic footage.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Key Safety & Processing Metrics")
    db_counts = db.get_summary_counts()
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Analyzed Frames", str(metrics.total_analyzed_frames), "Current session")
    with k2:
        render_kpi_card("Unique Pedestrians", str(metrics.unique_pedestrians), "ByteTrack IDs")
    with k3:
        render_kpi_card("Unique Motorcycles", str(metrics.unique_motorcycles), "Two-wheeler focus", accent_hex="#F59E0B")
    with k4:
        render_kpi_card("Warning Activations", str(metrics.total_warning_activations), "Session beacon triggers", accent_hex="#EF4444")
    with k5:
        render_kpi_card("Saved SQLite Events", str(db_counts["total_events"]), f"{db_counts['high_events']} HIGH / {db_counts['medium_events']} MED")

    st.markdown("### Quick Actions")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("Open Live Monitoring", use_container_width=True, type="primary"):
            st.session_state.nav_page = "Live Monitoring"
            st.rerun()
    with q2:
        if st.button("Run Batch Video Analysis", use_container_width=True):
            st.session_state.nav_page = "Video Analysis"
            st.rerun()
    with q3:
        if st.button("Configure Crossing Zone", use_container_width=True):
            st.session_state.nav_page = "Conflict Prediction"
            st.rerun()
    with q4:
        if st.button("View Safety Analytics", use_container_width=True):
            st.session_state.nav_page = "Safety Analytics"
            st.rerun()
