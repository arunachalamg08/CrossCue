"""Main Streamlit Entrypoint for CROSSCUE."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, DEFAULT_MODEL_NAME, THEME_COLORS, AppSettings
from dashboard.analytics_page import render_safety_analytics
from dashboard.event_history import render_event_history
from dashboard.monitoring import (
    render_conflict_prediction,
    render_live_monitoring,
    render_object_detection,
    render_video_analysis,
    render_warning_system,
    sync_snapshot_to_session,
)
from dashboard.overview import render_overview
from dashboard.settings import render_about, render_settings
from dashboard.styles import inject_custom_css, render_brand_banner
from modules.analytics import SessionMetrics
from modules.crossing_zone import CrossingZone
from modules.database import DatabaseManager
from modules.detection import DetectionSummary, YOLODetector
from modules.live_pipeline import RealtimeSafetyMonitor
from modules.risk_analysis import ConflictRiskEngine
from modules.tracking import ObjectTracker
from modules.warning_system import VirtualWarningBeacon

NAV_PAGES = [
    "Overview",
    "Live Monitoring",
    "Video Analysis",
    "Object Detection",
    "Conflict Prediction",
    "Warning System",
    "Safety Analytics",
    "Event History",
    "Settings",
    "About CrossCue",
]


@st.cache_resource(show_spinner="Loading CrossCue AI YOLO Detector...")
def get_shared_detector(model_name: str, device_preference: str) -> YOLODetector:
    """Cache YOLO model instance across Streamlit sessions to avoid duplicate memory load."""
    return YOLODetector(model_name=model_name, device_preference=device_preference)


def _init_session_state() -> None:
    if "settings" not in st.session_state:
        st.session_state.settings = AppSettings()
    settings: AppSettings = st.session_state.settings

    if "detector" not in st.session_state:
        st.session_state.detector = get_shared_detector(
            settings.model_name or DEFAULT_MODEL_NAME,
            settings.device_preference,
        )
    if "tracker" not in st.session_state:
        st.session_state.tracker = ObjectTracker(history_len=settings.track_history_len)
    if "crossing_zone" not in st.session_state:
        st.session_state.crossing_zone = CrossingZone()
    if "risk_engine" not in st.session_state:
        st.session_state.risk_engine = ConflictRiskEngine(settings.risk_config)
    if "beacon" not in st.session_state:
        st.session_state.beacon = VirtualWarningBeacon(
            cooldown_sec=settings.risk_config.alert_cooldown_sec,
            mute=settings.mute_audio,
        )
    if "db" not in st.session_state:
        st.session_state.db = DatabaseManager()
    if "session_metrics" not in st.session_state:
        st.session_state.session_metrics = SessionMetrics()

    if "live_monitor" not in st.session_state:
        st.session_state.live_monitor = RealtimeSafetyMonitor(
            detector=st.session_state.detector,
            tracker=st.session_state.tracker,
            crossing_zone=st.session_state.crossing_zone,
            risk_engine=st.session_state.risk_engine,
            beacon=st.session_state.beacon,
            db=st.session_state.db,
            session_metrics=st.session_state.session_metrics,
            settings=settings,
        )
    if "video_manager" not in st.session_state:
        st.session_state.video_manager = st.session_state.live_monitor.video_manager

    if "is_playing" not in st.session_state:
        st.session_state.is_playing = False
    if "last_frame_rgb" not in st.session_state:
        st.session_state.last_frame_rgb = None
    if "last_raw_frame_bgr" not in st.session_state:
        st.session_state.last_raw_frame_bgr = None
    if "last_tracks" not in st.session_state:
        st.session_state.last_tracks = []
    if "last_det_summary" not in st.session_state:
        st.session_state.last_det_summary = DetectionSummary()
    if "last_risk_result" not in st.session_state:
        st.session_state.last_risk_result = None
    if "last_inference_ms" not in st.session_state:
        st.session_state.last_inference_ms = 0.0
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Overview"


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Predictive Pedestrian & Two-Wheeler Safety",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    _init_session_state()

    # Keep session snapshot synchronized safely on main thread
    sync_snapshot_to_session()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:8px 4px 12px 4px; border-bottom:1px solid {THEME_COLORS['border']}; margin-bottom:12px;">
                <div style="font-size:22px; font-weight:800; letter-spacing:1.4px; color:#F8FAFC;">CROSSCUE</div>
                <div style="font-size:11px; color:#38BDF8; font-weight:600;">Predict the Danger. Warn Before the Collision.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Navigation",
            NAV_PAGES,
            index=NAV_PAGES.index(st.session_state.nav_page)
            if st.session_state.nav_page in NAV_PAGES
            else 0,
            label_visibility="collapsed",
        )
        st.session_state.nav_page = selected_page

        st.divider()
        det = st.session_state.detector
        beacon = st.session_state.beacon
        metrics = st.session_state.session_metrics
        snap = st.session_state.live_monitor.get_snapshot()
        b_color = THEME_COLORS.get(beacon.current_level, "#22C55E")
        cam_col = "#22C55E" if snap.camera_status in ("CONNECTED", "MONITORING") else ("#F59E0B" if snap.camera_status == "RECONNECTING" else "#94A3B8")
        st.markdown(
            f"""
            <div class="cc-card" style="padding:12px;">
                <div class="cc-kpi-label">System Status</div>
                <div style="font-size:12px; margin-top:6px; color:#CBD5E1; line-height:1.55;">
                    <b>Model:</b> {det.model_name}<br>
                    <b>Device:</b> {det.device.upper()} ({det.backend.upper()})<br>
                    <b>Camera:</b> <span style="color:{cam_col}; font-weight:700;">{snap.camera_status}</span><br>
                    <b>Beacon:</b> <span style="color:{b_color}; font-weight:700;">{beacon.state_info['color_name']} ({beacon.current_level})</span><br>
                    <b>Frames:</b> {metrics.total_analyzed_frames}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_brand_banner(selected_page)

    if selected_page == "Overview":
        render_overview()
    elif selected_page == "Live Monitoring":
        render_live_monitoring()
    elif selected_page == "Video Analysis":
        render_video_analysis()
    elif selected_page == "Object Detection":
        render_object_detection()
    elif selected_page == "Conflict Prediction":
        render_conflict_prediction()
    elif selected_page == "Warning System":
        render_warning_system()
    elif selected_page == "Safety Analytics":
        render_safety_analytics()
    elif selected_page == "Event History":
        render_event_history()
    elif selected_page == "Settings":
        render_settings()
    elif selected_page == "About CrossCue":
        render_about()


if __name__ == "__main__":
    main()
