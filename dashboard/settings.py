"""Settings and About CrossCue Pages."""

from __future__ import annotations

import streamlit as st

from config import AVAILABLE_MODELS, AppSettings, DEFAULT_MODEL_NAME, RiskConfig
from modules.detection import YOLODetector


def render_settings() -> None:
    """Render runtime AI, tracking, risk-engine, and beacon configuration controls."""
    settings: AppSettings = st.session_state.settings
    detector: YOLODetector = st.session_state.detector
    risk_engine = st.session_state.risk_engine
    beacon = st.session_state.beacon

    col_model, col_risk = st.columns(2)

    with col_model:
        st.subheader("AI Detection & Video Pipeline")
        model_idx = (
            AVAILABLE_MODELS.index(settings.model_name)
            if settings.model_name in AVAILABLE_MODELS
            else 0
        )
        chosen_model = st.selectbox("YOLO Pretrained Model", AVAILABLE_MODELS, index=model_idx)
        chosen_device = st.selectbox(
            "Inference Device",
            ["auto", "cpu"],
            index=0 if settings.device_preference == "auto" else 1,
        )
        conf = st.slider("Confidence Threshold", 0.10, 0.85, float(settings.confidence_threshold), 0.05)
        inf_size = st.select_slider(
            "Inference Frame Width (px)",
            options=[320, 480, 640],
            value=settings.inference_size if settings.inference_size in (320, 480, 640) else 640,
        )
        frame_skip = st.slider("Frame Skip (CPU Speed Boost)", 1, 10, int(settings.frame_skip))
        mute_audio = st.toggle("Mute Audible Beacon Alerts", value=bool(settings.mute_audio))

        if st.button("Apply Model & Pipeline Settings", type="primary"):
            settings.model_name = chosen_model
            settings.device_preference = chosen_device
            settings.confidence_threshold = conf
            settings.inference_size = int(inf_size)
            settings.frame_skip = int(frame_skip)
            settings.mute_audio = mute_audio
            beacon.set_mute(mute_audio)

            live_monitor = st.session_state.live_monitor
            live_monitor.update_runtime_options(
                confidence_threshold=conf,
                inference_size=int(inf_size),
                frame_skip=int(frame_skip),
                mute_audio=mute_audio,
            )
            with live_monitor._pipeline_lock:
                ok, msg = detector.load_model(chosen_model, chosen_device)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    with col_risk:
        st.subheader("Explainable Risk Engine Thresholds")
        rc = settings.risk_config
        med_th = st.slider("MEDIUM Risk Score Threshold", 0.20, 0.65, float(rc.medium_score_threshold), 0.05)
        high_th = st.slider("HIGH Risk Score Threshold", 0.50, 0.95, float(rc.high_score_threshold), 0.05)
        ttc_high = st.slider("HIGH TTC Horizon (s)", 0.5, 4.0, float(rc.ttc_high_sec), 0.25)
        ttc_med = st.slider("MEDIUM TTC Horizon (s)", 2.0, 8.0, float(rc.ttc_medium_sec), 0.5)
        pet_crit = st.slider("Sequential PET Window (s)", 0.5, 6.0, float(rc.pet_critical_sec), 0.25)
        smooth_win = st.slider("Temporal Smoothing Window (frames)", 1, 8, int(rc.smoothing_window))
        cooldown = st.slider("Alert Cooldown (seconds)", 1.0, 15.0, float(rc.alert_cooldown_sec), 0.5)
        two_w_mod = st.slider("Two-Wheeler Priority Multiplier", 1.0, 1.35, float(rc.two_wheeler_modifier), 0.02)

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Save Risk Thresholds", type="primary", use_container_width=True):
                if high_th <= med_th:
                    st.error("HIGH threshold must be strictly greater than MEDIUM threshold.")
                else:
                    rc.medium_score_threshold = med_th
                    rc.high_score_threshold = high_th
                    rc.ttc_high_sec = ttc_high
                    rc.ttc_medium_sec = ttc_med
                    rc.pet_critical_sec = pet_crit
                    rc.smoothing_window = int(smooth_win)
                    rc.alert_cooldown_sec = cooldown
                    rc.two_wheeler_modifier = two_w_mod
                    risk_engine.update_config(rc)
                    beacon.set_cooldown(cooldown)
                    st.success("Risk thresholds updated.")
        with c2:
            if st.button("Reset All Defaults", use_container_width=True):
                settings = AppSettings(model_name=DEFAULT_MODEL_NAME, risk_config=RiskConfig())
                st.session_state.settings = settings
                risk_engine.update_config(settings.risk_config)
                beacon.set_cooldown(settings.risk_config.alert_cooldown_sec)
                beacon.set_mute(settings.mute_audio)
                st.success("Restored default settings.")
                st.rerun()


def render_about() -> None:
    """Render project architecture, scientific assumptions, and judge demo guide."""
    st.markdown(
        """
        <div class="cc-card">
            <h3 style="margin-top:0;">About CROSSCUE</h3>
            <p style="color:#CBD5E1; line-height:1.6;">
                <b>CrossCue</b> (<i>"Predict the Danger. Warn Before the Collision."</i>) is a software-first
                roadside AI prototype designed for uncontrolled pedestrian crossings, bus stops, and market roads
                where pedestrians and approaching two-wheelers frequently share conflicting paths without
                expensive radar or hardware infrastructure.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="cc-card">
                <h4 style="margin-top:0; color:#38BDF8;">Modular System Architecture</h4>
                <ul style="color:#CBD5E1; font-size:14px; line-height:1.65;">
                    <li><b>A. Video Input Module:</b> MP4/AVI/MOV uploads, sample clips, optional webcam, frame resizing, skip &amp; FPS telemetry.</li>
                    <li><b>B. AI Object Detection:</b> Pretrained YOLO (<code>person</code>, <code>motorcycle</code>, <code>bicycle</code>, <code>car</code>, <code>bus</code>, <code>truck</code>) on CPU or GPU.</li>
                    <li><b>C. Object Tracking:</b> Persistent ByteTrack IDs, foot-point trajectory tails, smoothed image-space velocity &amp; direction.</li>
                    <li><b>D. Virtual Crossing Zone:</b> Normalized polygon/rectangle crosswalk region with entry &amp; approach detection.</li>
                    <li><b>E. Conflict Prediction Engine:</b> Relative closing speed, CPA trajectory intersection, image-space TTC &amp; sequential PET, temporal smoothing.</li>
                    <li><b>F. Virtual Warning Beacon:</b> GREEN / AMBER / RED simulated roadside alert with cooldown &amp; optional local sound.</li>
                    <li><b>G. Database &amp; Analytics:</b> Deduplicated SQLite persistence, Plotly charts, image-space hotspot map, CSV &amp; Markdown exports.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="cc-card">
                <h4 style="margin-top:0; color:#F59E0B;">Scientific Assumptions &amp; Limitations</h4>
                <ul style="color:#CBD5E1; font-size:14px; line-height:1.65;">
                    <li><b>Image-Space Only:</b> Without camera homography calibration, pixel/normalized distances are not real-world meters, and speeds are not km/h.</li>
                    <li><b>Heuristic Risk Score:</b> The 0–1 score is an explainable weighted indicator, not a statistically calibrated collision probability.</li>
                    <li><b>First-Order Kinematics:</b> TTC and PET estimates assume short-horizon constant velocity and may degrade under sharp turns or heavy occlusion.</li>
                    <li><b>No Proximity-Only False Alarms:</b> Stationary or diverging road users are explicitly guarded against triggering HIGH risk warnings.</li>
                    <li><b>Predicted Conflicts &ne; Accidents:</b> All logged events represent AI-predicted crossing conflicts for preventive warning and hotspot screening.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
