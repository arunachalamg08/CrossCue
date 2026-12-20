"""Live Monitoring, Video Analysis, Object Detection, Conflict Prediction, and Warning System pages."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    CAMERA_RESOLUTIONS,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_INFERENCE_SIZE,
    SAMPLE_VIDEO_DIR,
    SUPPORTED_CAMERA_INDEXES,
    SUPPORTED_VIDEO_EXTENSIONS,
    THEME_COLORS,
)
from dashboard.styles import render_kpi_card, risk_badge_html
from modules.crossing_zone import (
    ZONE_PRESETS,
    CrossingZone,
    parse_polygon_string,
    rectangle_to_polygon,
)
from modules.detection import DetectionSummary, YOLODetector
from modules.live_pipeline import LiveMonitorSnapshot, RealtimeSafetyMonitor
from modules.risk_analysis import FrameRiskResult
from modules.tracking import TrackedObject
from modules.video_input import (
    resize_frame_for_inference,
    save_uploaded_video,
)


def _list_sample_videos() -> List[Path]:
    if not SAMPLE_VIDEO_DIR.exists():
        return []
    return sorted(
        [p for p in SAMPLE_VIDEO_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS]
    )


def sync_snapshot_to_session() -> LiveMonitorSnapshot:
    """Copy latest thread-safe pipeline snapshot into session_state on the main thread."""
    live_monitor: RealtimeSafetyMonitor = st.session_state.live_monitor
    snap = live_monitor.get_snapshot()
    if snap.annotated_frame_rgb is not None:
        st.session_state.last_raw_frame_bgr = snap.raw_frame_bgr
        st.session_state.last_frame_rgb = snap.annotated_frame_rgb
        st.session_state.last_tracks = snap.tracks
        st.session_state.last_det_summary = snap.det_summary
        st.session_state.last_risk_result = snap.risk_result
        st.session_state.last_inference_ms = snap.latency_ms
    return snap


def _reset_analysis_session(reset_metrics: bool = True) -> None:
    """Reset tracker, risk engine, beacon, and optionally session metrics."""
    st.session_state.live_monitor.reset_monitoring()
    st.session_state.last_frame_rgb = None
    st.session_state.last_raw_frame_bgr = None
    st.session_state.last_tracks = []
    st.session_state.last_det_summary = DetectionSummary()
    st.session_state.last_risk_result = None
    st.session_state.last_inference_ms = 0.0
    if reset_metrics:
        st.session_state.session_metrics.reset()


def process_frame_pipeline(
    raw_frame_bgr: np.ndarray,
    frame_idx: int,
    video_fps: float,
    source_name: str,
    show_trajectories: bool = True,
    show_arrows: bool = True,
    show_zone: bool = True,
    allow_audio: bool = True,
) -> Tuple[np.ndarray, FrameRiskResult, List[TrackedObject], DetectionSummary, float, Optional[str]]:
    """Synchronous single-frame processing helper used by batch Video Analysis."""
    settings = st.session_state.settings
    detector: YOLODetector = st.session_state.detector
    tracker = st.session_state.tracker
    risk_engine = st.session_state.risk_engine
    beacon = st.session_state.beacon
    db = st.session_state.db
    metrics = st.session_state.session_metrics
    crossing_zone: CrossingZone = st.session_state.crossing_zone

    proc_frame, _ = resize_frame_for_inference(raw_frame_bgr, settings.inference_size)
    timestamp_sec = frame_idx / max(1.0, float(video_fps))

    t0 = time.perf_counter()
    tracks, det_summary, track_warn = tracker.update(
        detector=detector,
        frame=proc_frame,
        frame_idx=frame_idx,
        timestamp_sec=timestamp_sec,
        conf_threshold=settings.confidence_threshold,
        imgsz=settings.inference_size,
    )
    risk_result = risk_engine.analyze_frame(
        tracks=tracks,
        crossing_zone=crossing_zone,
        frame_shape=proc_frame.shape,
        frame_idx=frame_idx,
        timestamp_sec=timestamp_sec,
    )
    beacon_record = beacon.update(risk_result, allow_audio=allow_audio)

    logged_by_level: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
    for ev in risk_result.loggable_events:
        if ev.risk_level not in ("MEDIUM", "HIGH"):
            continue
        inserted_id = db.log_event(
            video_source=source_name,
            frame_idx=frame_idx,
            video_time_sec=timestamp_sec,
            pedestrian_track_id=ev.pedestrian_id,
            vehicle_track_id=ev.vehicle_id,
            vehicle_class=ev.vehicle_class,
            risk_level=ev.risk_level,
            risk_score=ev.smoothed_score,
            estimated_ttc_sec=(ev.ttc_est_sec if ev.ttc_reliable else None),
            estimated_pet_sec=ev.pet_est_sec,
            conflict_location_norm=ev.conflict_point_norm,
            conflict_location_px=ev.conflict_point_px,
            warning_activated=(beacon_record is not None or beacon.is_active),
            explanation=ev.explanation,
        )
        if inserted_id is not None:
            logged_by_level[ev.risk_level] = logged_by_level.get(ev.risk_level, 0) + 1

    metrics.record_frame(
        det_summary=det_summary,
        risk_result=risk_result,
        unique_pedestrians=tracker.unique_pedestrians_count,
        unique_motorcycles=tracker.unique_motorcycles_count,
        unique_vehicles=tracker.unique_vehicles_count,
        warning_activated_count=beacon.total_activations,
        logged_events_count_by_level=logged_by_level,
    )

    annotated = proc_frame.copy()
    if show_zone:
        annotated = crossing_zone.draw_overlay(
            annotated,
            risk_level=risk_result.overall_risk_level,
            pedestrians_in_zone=risk_result.pedestrians_in_zone,
            vehicles_approaching=risk_result.vehicles_approaching_zone,
        )
    annotated = tracker.draw_tracks(
        annotated,
        tracks,
        show_trajectories=show_trajectories,
        show_velocity_arrows=show_arrows,
    )
    annotated = risk_engine.draw_conflict_overlays(annotated, risk_result, tracks)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    st.session_state.last_raw_frame_bgr = proc_frame
    st.session_state.last_frame_rgb = annotated_rgb
    st.session_state.last_tracks = tracks
    st.session_state.last_det_summary = det_summary
    st.session_state.last_risk_result = risk_result
    st.session_state.last_inference_ms = elapsed_ms

    return annotated_rgb, risk_result, tracks, det_summary, elapsed_ms, track_warn


def _camera_status_badge(status: str) -> str:
    palette = {
        "MONITORING": "#22C55E",
        "CONNECTED": "#38BDF8",
        "RECONNECTING": "#F59E0B",
        "COMPLETED": "#A78BFA",
        "DISCONNECTED": "#94A3B8",
        "ERROR": "#EF4444",
    }
    col = palette.get(status, "#94A3B8")
    return (
        f'<span class="cc-badge" style="background:{col}22; color:{col}; '
        f'border:1px solid {col};">{status}</span>'
    )


def _render_source_selector(key_prefix: str = "mon", default_live_webcam: bool = True) -> Tuple[str, int, int, int]:
    """TOP SECTION: Camera Settings & Input Source (USB/built-in webcam, RTSP, Upload, Sample)."""
    live_monitor: RealtimeSafetyMonitor = st.session_state.live_monitor
    snap = live_monitor.get_snapshot()

    options = [
        "Live Camera (USB / Laptop Webcam)",
        "IP Camera (RTSP URL)",
        "Upload Video File (MP4, AVI, MOV)",
        "Sample Traffic Video",
    ]
    default_idx = 0 if default_live_webcam else 3

    cam_index = DEFAULT_CAMERA_INDEX
    cam_w, cam_h = 640, 480

    with st.expander("Camera Settings & Input Source", expanded=True):
        top_hdr1, top_hdr2 = st.columns([2.0, 1.2])
        with top_hdr1:
            source_mode = st.radio(
                "Select Input Mode",
                options,
                index=default_idx,
                horizontal=True,
                key=f"{key_prefix}_src_mode",
            )
        with top_hdr2:
            st.markdown(
                f"""
                <div style="text-align:right; padding-top:8px;">
                    <span style="font-size:12px; color:#94A3B8; font-weight:700;">CONNECTION: </span>
                    {_camera_status_badge(snap.camera_status)}
                    <div style="font-size:12px; color:#CBD5E1; margin-top:4px;">
                        {snap.source_name} ({snap.source_resolution})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if source_mode == "Live Camera (USB / Laptop Webcam)":
            scan_key = f"{key_prefix}_camera_scan"
            if scan_key not in st.session_state:
                devices, rec_idx = live_monitor.scan_cameras()
                st.session_state[scan_key] = devices
                st.session_state[f"{key_prefix}_cam_idx_sel"] = rec_idx
            devices = st.session_state[scan_key]

            dev_map = {d.index: d for d in devices}

            def _fmt_cam(idx: int) -> str:
                d = dev_map.get(idx)
                if d is None:
                    return f"Camera #{idx}"
                avail = f"{d.status_text} ({d.resolution})" if d.is_available else d.status_text
                return f"Index {idx} — {d.label} [{avail}]"

            wc0, wc1, wc2, wc3, wc4 = st.columns([0.85, 1.4, 1.15, 0.85, 0.85])
            with wc0:
                st.write("")
                if st.button("Scan Cameras", key=f"{key_prefix}_scan_cams", use_container_width=True):
                    devices, rec_idx = live_monitor.scan_cameras()
                    st.session_state[scan_key] = devices
                    if not live_monitor.is_camera_open:
                        st.session_state[f"{key_prefix}_cam_idx_sel"] = rec_idx
                    st.rerun()
            with wc1:
                cam_index = int(
                    st.selectbox(
                        "Camera Selection (Indexes 0–3)",
                        list(SUPPORTED_CAMERA_INDEXES),
                        format_func=_fmt_cam,
                        key=f"{key_prefix}_cam_idx_sel",
                    )
                )
            with wc2:
                res_label = st.selectbox(
                    "Camera Resolution",
                    list(CAMERA_RESOLUTIONS.keys()),
                    index=0,
                    key=f"{key_prefix}_cam_res",
                )
                cam_w, cam_h = CAMERA_RESOLUTIONS[res_label]
            with wc3:
                st.write("")
                if st.button("Start Camera", key=f"{key_prefix}_start_cam", type="primary", use_container_width=True):
                    ok, msg = live_monitor.connect_webcam(camera_index=cam_index, width=cam_w, height=cam_h)
                    st.session_state[scan_key], _ = live_monitor.scan_cameras(preferred_index=cam_index)
                    sync_snapshot_to_session()
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
            with wc4:
                st.write("")
                if st.button("Stop Camera", key=f"{key_prefix}_stop_cam", use_container_width=True, disabled=not live_monitor.is_camera_open):
                    live_monitor.stop_camera()
                    st.session_state[scan_key], _ = live_monitor.scan_cameras(preferred_index=cam_index)
                    st.info("Camera stopped and released.")
                    st.rerun()

            ext_usb = st.checkbox(
                "Using External USB Webcam at selected index",
                value=(cam_index != 0),
                key=f"{key_prefix}_ext_usb_flag",
                help="Select the OpenCV camera index (0–3) corresponding to your external USB webcam above.",
            )

            # Compact real availability strip for indexes 0..3
            avail_pills = []
            for d in devices:
                c_hex = "#22C55E" if d.is_available else "#64748B"
                res_note = f" · {d.resolution}" if d.is_available else ""
                usb_tag = " [Selected USB]" if (ext_usb and d.index == cam_index) else ""
                avail_pills.append(
                    f'<span class="cc-badge" style="background:{c_hex}22; color:{c_hex}; border:1px solid {c_hex}; margin-right:6px;">'
                    f'{d.label}{usb_tag}: {d.status_text}{res_note}</span>'
                )
            st.markdown(" ".join(avail_pills), unsafe_allow_html=True)

            if snap.camera_status in ("ERROR", "DISCONNECTED") and snap.last_error:
                st.error(snap.last_error)

        elif source_mode == "IP Camera (RTSP URL)":
            rc1, rc2, rc3 = st.columns([2.2, 0.9, 0.9])
            with rc1:
                rtsp_url = st.text_input(
                    "IP Camera Stream URL (RTSP / HTTP)",
                    placeholder="rtsp://username:password@192.168.1.50:554/stream1",
                    key=f"{key_prefix}_rtsp_url",
                )
            with rc2:
                st.write("")
                if st.button("Connect Stream", key=f"{key_prefix}_open_rtsp", type="primary", use_container_width=True):
                    ok, msg = live_monitor.connect_rtsp(rtsp_url)
                    sync_snapshot_to_session()
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
            with rc3:
                st.write("")
                if st.button("Stop Stream", key=f"{key_prefix}_stop_rtsp", use_container_width=True, disabled=not live_monitor.is_camera_open):
                    live_monitor.stop_camera()
                    st.rerun()

        elif source_mode == "Upload Video File (MP4, AVI, MOV)":
            uploaded = st.file_uploader(
                "Upload recorded traffic video",
                type=["mp4", "avi", "mov"],
                accept_multiple_files=False,
                key=f"{key_prefix}_uploader",
            )
            if uploaded is not None:
                if st.button("Open Uploaded Video", key=f"{key_prefix}_open_upload", type="primary"):
                    tmp_path, err = save_uploaded_video(uploaded)
                    if err or tmp_path is None:
                        st.error(err or "Failed to load uploaded file.")
                    else:
                        ok, msg = live_monitor.connect_file(tmp_path, display_name=uploaded.name)
                        sync_snapshot_to_session()
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

        else:
            samples = _list_sample_videos()
            if not samples:
                st.warning("No sample videos found in `data/sample_videos/`. Please upload a video file.")
            else:
                sample_names = [p.name for p in samples]
                chosen = st.selectbox("Choose Sample Video", sample_names, key=f"{key_prefix}_sample_sel")
                if st.button("Load Sample Video", key=f"{key_prefix}_load_sample", type="primary"):
                    chosen_path = SAMPLE_VIDEO_DIR / chosen
                    ok, msg = live_monitor.connect_file(chosen_path, display_name=chosen)
                    sync_snapshot_to_session()
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        return source_mode, cam_index, cam_w, cam_h


def _render_live_feed_body() -> None:
    """Render Live Monitoring, Risk Monitoring, Performance, and Warning sections."""
    live_monitor: RealtimeSafetyMonitor = st.session_state.live_monitor
    snap = sync_snapshot_to_session()
    rr: Optional[FrameRiskResult] = snap.risk_result
    det_s = snap.det_summary

    if snap.last_error:
        st.error(snap.last_error)
    elif snap.last_warning_msg:
        st.warning(snap.last_warning_msg)
    elif snap.camera_status == "RECONNECTING":
        st.warning(snap.status_message)
    elif snap.camera_status == "COMPLETED":
        st.success(snap.status_message)

    # PERFORMANCE SECTION
    st.markdown(
        f"""
        <div class="cc-card" style="padding:10px 16px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <span class="cc-kpi-label" style="margin-right:8px;">PERFORMANCE &amp; CAMERA HEALTH</span>
                    {_camera_status_badge(snap.camera_status)}
                    <span style="color:#E2E8F0; font-size:13px; margin-left:10px;">
                        <b>Source:</b> {snap.source_name} ({snap.source_resolution})
                    </span>
                </div>
                <div style="font-size:13px; color:#CBD5E1;">
                    <b>Pipeline FPS:</b> {snap.processing_fps:.1f} &nbsp;|&nbsp;
                    <b>Capture FPS:</b> {snap.capture_fps:.1f} &nbsp;|&nbsp;
                    <b>Inference Time:</b> {snap.inference_ms:.0f} ms &nbsp;|&nbsp;
                    <b>Processed Frames:</b> {snap.total_analyzed_frames}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_vid, col_side = st.columns([1.62, 1.0])

    # LIVE MONITORING SECTION
    with col_vid:
        st.markdown("##### Live Camera Monitoring Feed")
        if snap.annotated_frame_rgb is not None:
            st.image(snap.annotated_frame_rgb, channels="RGB", use_container_width=True)
        else:
            st.markdown(
                """
                <div class="cc-card" style="height:360px; display:flex; flex-direction:column; align-items:center; justify-content:center; color:#94A3B8; text-align:center;">
                    <div style="font-size:16px; font-weight:700; color:#E2E8F0; margin-bottom:6px;">
                        Live Camera / AI Monitoring Standby
                    </div>
                    <div style="font-size:13px; max-width:460px;">
                        Select your camera in <b>Camera Settings</b> above and click <b>Start Camera</b> or <b>Start Monitoring</b> to stream live YOLO detections, ByteTrack trails, and crossing-zone conflict analysis.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # RISK MONITORING SECTION (Explanation + Pair Details)
        st.markdown("##### Risk Monitoring & Conflict Explanation")
        curr_risk_lvl = rr.overall_risk_level if rr else snap.beacon_level
        curr_risk_score = f"{rr.overall_score:.2f}" if rr else "0.00"
        warn_status_txt = "ACTIVE WARNING" if snap.beacon_active else "NORMAL MONITORING"
        exp_text = (
            rr.summary_explanation
            if rr is not None
            else "Awaiting live tracked movement frames for crossing conflict evaluation."
        )
        st.markdown(
            f"""
            <div class="cc-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <div>
                        <span class="cc-kpi-label">Current Risk Level:</span>
                        {risk_badge_html(curr_risk_lvl)}
                        <span style="color:#E2E8F0; font-size:13px; margin-left:10px;">
                            <b>Score:</b> {curr_risk_score} &nbsp;|&nbsp;
                            <b>Warning:</b> {warn_status_txt}
                        </span>
                    </div>
                    <span style="font-size:12px; color:#94A3B8;">
                        {f"Frame #{rr.frame_idx} @ {rr.timestamp_sec:.2f}s" if rr else "Standby"}
                    </span>
                </div>
                <p style="color:#E2E8F0; font-size:13px; margin:8px 0 0 0;">{exp_text}</p>
                <p style="color:#94A3B8; font-size:11px; margin:6px 0 0 0;">
                    <i>Image-space heuristic estimate only (not calibrated road distance/speed or validated collision probability).</i>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # WARNING & RISK METRICS SECTION
    with col_side:
        st.markdown("##### Virtual Warning Beacon")
        st.markdown(snap.beacon_html, unsafe_allow_html=True)
        warn_ts_display = snap.last_warning_timestamp or "None yet"
        st.markdown(
            f"""
            <div class="cc-card" style="padding:12px 14px;">
                <div class="cc-kpi-label">Warning Status &amp; Activation</div>
                <div style="font-size:13px; color:#E2E8F0; margin-top:4px;">
                    <b>Message:</b> {snap.beacon_headline}<br>
                    <b>Last Activation Timestamp:</b> {warn_ts_display}<br>
                    <b>Details:</b> <span style="color:#CBD5E1;">{snap.last_warning_message}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("##### Live Risk & Detection Counts")
        m1, m2, m3 = st.columns(3)
        m1.metric("Pedestrians", det_s.pedestrians)
        m2.metric("Motorcycles", det_s.motorcycles)
        m3.metric("Total Vehicles", det_s.total_vehicles)

        m4, m5, m6 = st.columns(3)
        m4.metric("Risk Level", curr_risk_lvl)
        m5.metric("Risk Score", curr_risk_score)
        m6.metric("Warning Status", "ACTIVE" if snap.beacon_active else "CLEAR")

        m7, m8, m9 = st.columns(3)
        m7.metric("FPS", f"{snap.processing_fps:.1f}")
        m8.metric("Inference", f"{snap.inference_ms:.0f} ms")
        m9.metric("Frames", snap.total_analyzed_frames)

        if rr is not None and rr.active_assessments:
            rows = [
                {
                    "Ped": f"#{a.pedestrian_id}",
                    "Veh": f"{a.vehicle_class} #{a.vehicle_id}",
                    "Risk": a.risk_level,
                    "Score": round(a.smoothed_score, 2),
                    "TTC(s)": round(a.ttc_est_sec, 2) if a.ttc_est_sec is not None else None,
                }
                for a in rr.active_assessments[:5]
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Trigger one full rerun if background capture stopped itself (e.g. EOF or fatal disconnect)
    if st.session_state.get("_was_monitoring_ui", False) and not live_monitor.is_monitoring:
        st.session_state._was_monitoring_ui = False
        st.rerun()


@st.fragment(run_every=0.15)
def _live_feed_fragment() -> None:
    """Controlled Streamlit fragment refresh loop for non-blocking live monitoring."""
    _render_live_feed_body()


def render_live_monitoring() -> None:
    """Render the real-time Live Monitoring dashboard page."""
    detector: YOLODetector = st.session_state.detector
    live_monitor: RealtimeSafetyMonitor = st.session_state.live_monitor
    settings = st.session_state.settings

    if not detector.is_ready:
        st.error(detector.load_error or "YOLO detector failed to initialize.")

    source_mode, cam_index, cam_w, cam_h = _render_source_selector("live", default_live_webcam=True)

    # Real-time performance & display options
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        conf_val = st.slider(
            "Detection Confidence",
            min_value=0.15,
            max_value=0.85,
            value=float(settings.confidence_threshold),
            step=0.05,
        )
    with c2:
        inf_size_val = st.select_slider(
            "Inference Width (px)",
            options=[320, 480, 640],
            value=settings.inference_size if settings.inference_size in (320, 480, 640) else DEFAULT_INFERENCE_SIZE,
        )
    with c3:
        frame_skip_val = st.slider("Frame Skip", min_value=1, max_value=8, value=int(settings.frame_skip))
    with c4:
        mute_val = st.toggle("Mute Beacon Audio", value=bool(settings.mute_audio))

    # Monitoring controls
    b1, b2, b3, b4, b5 = st.columns([1.1, 1.1, 1.1, 1.0, 1.4])
    with b1:
        if st.button(
            "Start Monitoring",
            use_container_width=True,
            type="primary",
            disabled=(not detector.is_ready or live_monitor.is_monitoring),
        ):
            if not live_monitor.is_camera_open and source_mode == "Live Camera (USB / Laptop Webcam)":
                ok_cam, msg_cam = live_monitor.connect_webcam(camera_index=cam_index, width=cam_w, height=cam_h)
                if not ok_cam:
                    st.error(msg_cam)
            if live_monitor.is_camera_open:
                ok_start, msg_start = live_monitor.start_monitoring()
                if ok_start:
                    st.session_state._was_monitoring_ui = True
                    st.rerun()
                else:
                    st.error(msg_start)
            elif source_mode != "Live Camera (USB / Laptop Webcam)":
                st.warning("Connect an RTSP stream, upload a video, or load a sample video above first.")
    with b2:
        if st.button(
            "Stop Monitoring",
            use_container_width=True,
            disabled=(not live_monitor.is_monitoring),
        ):
            live_monitor.stop_monitoring()
            st.session_state._was_monitoring_ui = False
            st.rerun()
    with b3:
        if st.button(
            "Reset Monitoring",
            use_container_width=True,
        ):
            live_monitor.reset_monitoring()
            sync_snapshot_to_session()
            st.rerun()
    with b4:
        if st.button(
            "Step 1 Frame",
            use_container_width=True,
            disabled=(not live_monitor.is_camera_open or live_monitor.is_monitoring or not detector.is_ready),
        ):
            ok_step, msg_step = live_monitor.step_once()
            sync_snapshot_to_session()
            if not ok_step:
                st.warning(msg_step)
    with b5:
        show_traj = st.checkbox("Trajectories & Vectors", value=True)
        show_zone = st.checkbox("Crossing Zone Overlay", value=True)

    # Apply live tuning updates safely without restarting camera
    live_monitor.update_runtime_options(
        confidence_threshold=conf_val,
        inference_size=int(inf_size_val),
        frame_skip=int(frame_skip_val),
        show_trajectories=show_traj,
        show_arrows=show_traj,
        show_zone=show_zone,
        mute_audio=mute_val,
    )

    if live_monitor.is_monitoring:
        st.session_state._was_monitoring_ui = True
        _live_feed_fragment()
    else:
        _render_live_feed_body()


def render_video_analysis() -> None:
    """Render the Video Analysis page for frame seeking and batch processing."""
    detector: YOLODetector = st.session_state.detector
    live_monitor: RealtimeSafetyMonitor = st.session_state.live_monitor
    video_mgr = st.session_state.video_manager
    settings = st.session_state.settings

    _render_source_selector("va", default_live_webcam=False)

    if not video_mgr.is_open or video_mgr.metadata is None:
        st.info("Load a sample or uploaded traffic video above to perform batch processing or frame-by-frame inspection.")
        return

    meta = video_mgr.metadata
    st.markdown(
        f"""
        <div class="cc-card">
            <b>Loaded Source:</b> {meta.source_name} &nbsp;|&nbsp;
            <b>Resolution:</b> {meta.width}x{meta.height} &nbsp;|&nbsp;
            <b>FPS:</b> {meta.fps:.1f} &nbsp;|&nbsp;
            <b>Total Frames:</b> {meta.total_frames} &nbsp;|&nbsp;
            <b>Duration:</b> {meta.duration_sec:.1f}s
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c = st.columns([1.2, 1.0, 1.0])
    with col_a:
        batch_n = st.number_input("Frames to Analyze in Batch", min_value=5, max_value=2000, value=60, step=15)
    with col_b:
        batch_skip = st.slider("Batch Frame Skip", min_value=1, max_value=10, value=max(1, int(settings.frame_skip)))
    with col_c:
        st.write("")
        run_batch = st.button("Run Batch Analysis", type="primary", use_container_width=True, disabled=not detector.is_ready)

    if meta.source_type == "file" and meta.total_frames > 0:
        seek_target = st.slider(
            "Jump to Frame Index",
            min_value=0,
            max_value=max(0, meta.total_frames - 1),
            value=min(video_mgr.current_frame_index, max(0, meta.total_frames - 1)),
        )
        if st.button("Analyze Selected Frame"):
            if live_monitor.is_monitoring:
                live_monitor.stop_monitoring()
            video_mgr.seek_frame(seek_target)
            ok, f_bgr, f_idx = video_mgr.read_frame(frame_skip=1)
            if ok and f_bgr is not None:
                process_frame_pipeline(
                    raw_frame_bgr=f_bgr,
                    frame_idx=f_idx,
                    video_fps=meta.fps,
                    source_name=meta.source_name,
                    allow_audio=False,
                )

    if run_batch:
        if live_monitor.is_monitoring:
            live_monitor.stop_monitoring()
        progress_bar = st.progress(0, text="Starting batch video analysis...")
        preview_slot = st.empty()
        processed = 0
        for i in range(int(batch_n)):
            ok, f_bgr, f_idx = video_mgr.read_frame(frame_skip=batch_skip)
            if not ok or f_bgr is None:
                break
            rgb, rr, _, _, ms, _ = process_frame_pipeline(
                raw_frame_bgr=f_bgr,
                frame_idx=f_idx,
                video_fps=meta.fps,
                source_name=meta.source_name,
                allow_audio=False,
            )
            processed += 1
            if i % 3 == 0 or i == int(batch_n) - 1:
                preview_slot.image(rgb, channels="RGB", caption=f"Frame {f_idx} | Risk: {rr.overall_risk_level} ({rr.overall_score:.2f}) | {ms:.0f} ms", use_container_width=True)
            progress_bar.progress(min(1.0, (i + 1) / float(batch_n)), text=f"Processed {processed} frames (Frame #{f_idx})...")

        progress_bar.progress(1.0, text=f"Batch complete: {processed} frames analyzed.")
        st.success(f"Analyzed {processed} frames. View Safety Analytics or Event History for full reports.")

    if st.session_state.last_frame_rgb is not None and not run_batch:
        st.image(st.session_state.last_frame_rgb, channels="RGB", caption="Latest Analyzed Video Frame", use_container_width=True)


def render_object_detection() -> None:
    """Render the dedicated AI Object Detection inspection page."""
    detector: YOLODetector = st.session_state.detector
    settings = st.session_state.settings

    st.markdown(
        """
        <div class="cc-card">
            <h4 style="margin:0 0 6px 0;">YOLO Road-User Object Detection Inspector</h4>
            <p style="color:#CBD5E1; margin:0; font-size:13px;">
                Runs real pretrained YOLO inference across the 6 target COCO road-user classes
                (<code>person</code>, <code>motorcycle</code>, <code>bicycle</code>, <code>car</code>,
                <code>bus</code>, <code>truck</code>), separating vulnerable pedestrians from motorized vehicles.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        conf = st.slider(
            "Live Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(settings.confidence_threshold),
            step=0.05,
            key="det_page_conf",
        )
        settings.confidence_threshold = conf
    with c2:
        img_upload = st.file_uploader("Optional: Test Detection on a Traffic Image (JPG/PNG)", type=["jpg", "jpeg", "png"])

    frame_bgr: Optional[np.ndarray] = None
    if img_upload is not None:
        raw_bytes = np.frombuffer(img_upload.read(), dtype=np.uint8)
        frame_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            st.error("Could not decode uploaded image file.")
    elif st.session_state.last_raw_frame_bgr is not None:
        frame_bgr = st.session_state.last_raw_frame_bgr
    elif st.session_state.video_manager.is_open:
        ok, f, _ = st.session_state.video_manager.read_frame(frame_skip=1)
        if ok:
            frame_bgr = f

    if frame_bgr is None:
        st.info("Start Live Monitoring, load a video, or upload a traffic image above to inspect YOLO detections.")
        return

    if not detector.is_ready:
        st.error(detector.load_error or "Detector unavailable.")
        return

    t0 = time.perf_counter()
    detections, summary = detector.detect(frame_bgr, conf_threshold=conf, imgsz=settings.inference_size)
    inf_ms = (time.perf_counter() - t0) * 1000.0
    annotated = detector.draw_detections(frame_bgr, detections)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Objects", summary.total_objects)
    k2.metric("Pedestrians", summary.pedestrians)
    k3.metric("Motorcycles", summary.motorcycles)
    k4.metric("Motorized Vehicles", summary.motorized_vehicles)
    k5.metric("Inference Time", f"{inf_ms:.0f} ms")

    col_img, col_tbl = st.columns([1.4, 1.0])
    with col_img:
        st.image(annotated_rgb, channels="RGB", caption=f"Real YOLO Output ({detector.model_name} on {detector.device.upper()})", use_container_width=True)
    with col_tbl:
        if detections:
            rows = [
                {
                    "Class": d.class_name,
                    "Role": d.category,
                    "Motorized": "Yes" if d.is_motorized else "No",
                    "Confidence": round(d.confidence, 3),
                    "BBox (x1,y1,x2,y2)": f"({int(d.bbox_xyxy[0])}, {int(d.bbox_xyxy[1])}, {int(d.bbox_xyxy[2])}, {int(d.bbox_xyxy[3])})",
                }
                for d in detections
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Zero road-user objects detected at current confidence threshold.")


def render_conflict_prediction() -> None:
    """Render the Virtual Crossing Zone Configurator and Conflict Risk Engine Inspector."""
    zone: CrossingZone = st.session_state.crossing_zone
    risk_cfg = st.session_state.risk_engine.config
    rr: Optional[FrameRiskResult] = st.session_state.last_risk_result

    col_zone, col_preview = st.columns([1.05, 1.25])
    with col_zone:
        st.subheader("Virtual Pedestrian Crossing Zone")
        preset_names = list(ZONE_PRESETS.keys()) + ["Custom Rectangle", "Custom Polygon"]
        mode_choice = st.selectbox("Zone Configuration Mode", preset_names, index=0)

        if mode_choice in ZONE_PRESETS:
            if st.button("Apply Preset Zone", type="primary"):
                zone.points = list(ZONE_PRESETS[mode_choice])
                zone.name = mode_choice
                zone.mode = "polygon"
                st.success(f"Applied '{mode_choice}' crossing zone.")
        elif mode_choice == "Custom Rectangle":
            xs = [p[0] for p in zone.points]
            ys = [p[1] for p in zone.points]
            r1, r2 = st.columns(2)
            with r1:
                x1, x2 = st.slider("Horizontal Span [X1, X2]", 0.0, 1.0, (float(min(xs)), float(max(xs))), 0.02)
            with r2:
                y1, y2 = st.slider("Vertical Span [Y1, Y2]", 0.0, 1.0, (float(min(ys)), float(max(ys))), 0.02)
            if st.button("Apply Rectangular Zone", type="primary"):
                zone.points = rectangle_to_polygon(x1, y1, x2, y2)
                zone.name = "Custom Rectangle"
                zone.mode = "rectangle"
                st.success("Updated rectangular crossing zone for this session.")
        else:
            default_txt = "; ".join([f"{x:.2f},{y:.2f}" for x, y in zone.points])
            poly_txt = st.text_area("Polygon Vertices (normalized x,y separated by ';')", value=default_txt, height=90)
            if st.button("Apply Polygon Zone", type="primary"):
                pts, err = parse_polygon_string(poly_txt)
                if err or pts is None:
                    st.error(err)
                else:
                    zone.points = pts
                    zone.name = "Custom Polygon"
                    zone.mode = "polygon"
                    st.success("Updated polygon crossing zone for this session.")

        st.markdown(
            f"""
            <div class="cc-card" style="margin-top:10px;">
                <div class="cc-kpi-label">Active Risk Engine Assumptions & Thresholds</div>
                <ul style="color:#CBD5E1; font-size:13px; margin:8px 0 0 16px; line-height:1.6;">
                    <li><b>Medium / High Thresholds:</b> {risk_cfg.medium_score_threshold:.2f} / {risk_cfg.high_score_threshold:.2f}</li>
                    <li><b>Image-Space TTC High / Medium:</b> &le; {risk_cfg.ttc_high_sec:.1f}s / &le; {risk_cfg.ttc_medium_sec:.1f}s</li>
                    <li><b>Sequential PET Critical Window:</b> &le; {risk_cfg.pet_critical_sec:.1f}s</li>
                    <li><b>Two-Wheeler Priority Modifier:</b> &times;{risk_cfg.two_wheeler_modifier:.2f} (capped at 1.00)</li>
                    <li><b>Proximity Guard:</b> Stationary or diverging objects cannot trigger HIGH risk.</li>
                </ul>
                <p style="color:#94A3B8; font-size:12px; margin:8px 0 0 0;">
                    <i>Note: Distances, velocities, TTC, and PET are uncalibrated image-space estimates, not physical meters or km/h.</i>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_preview:
        st.subheader("Crossing Zone Visual Preview")
        base_bgr = st.session_state.last_raw_frame_bgr
        if base_bgr is None:
            base_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
            base_bgr[:] = (22, 34, 63)
            cv2.putText(base_bgr, "Crossing Zone Canvas (load video/camera for live frame)", (70, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (148, 163, 184), 1, cv2.LINE_AA)
        preview = zone.draw_overlay(
            base_bgr.copy(),
            risk_level=rr.overall_risk_level if rr else "LOW",
            pedestrians_in_zone=rr.pedestrians_in_zone if rr else 0,
            vehicles_approaching=rr.vehicles_approaching_zone if rr else 0,
        )
        st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    st.subheader("Latest Pair-by-Pair Conflict Predictions")
    if rr is None or not rr.active_assessments:
        st.info("No active pedestrian-vehicle interaction pairs in the latest analyzed frame.")
    else:
        rows = [
            {
                "Ped ID": a.pedestrian_id,
                "Veh ID": a.vehicle_id,
                "Vehicle Class": a.vehicle_class,
                "Risk Level": a.risk_level,
                "Smoothed Score": round(a.smoothed_score, 3),
                "Norm Dist (diag)": round(a.norm_distance, 3),
                "Closing Speed": round(a.closing_speed_norm, 3),
                "Est. TTC (s)": round(a.ttc_est_sec, 2) if a.ttc_est_sec is not None else None,
                "Est. PET (s)": round(a.pet_est_sec, 2) if a.pet_est_sec is not None else None,
                "Ped In Zone": a.ped_in_zone,
                "Veh Approaching": a.veh_approaching_zone,
                "Explanation": a.explanation,
            }
            for a in rr.active_assessments
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_warning_system() -> None:
    """Render the dedicated Virtual Roadside Warning Beacon control & history page."""
    beacon = st.session_state.beacon
    settings = st.session_state.settings

    col_b, col_ctrl = st.columns([1.2, 1.0])
    with col_b:
        st.markdown(beacon.render_html(), unsafe_allow_html=True)

    with col_ctrl:
        st.markdown('<div class="cc-card">', unsafe_allow_html=True)
        st.subheader("Beacon Controls")
        mute = st.toggle("Mute Local Audible Alert", value=bool(settings.mute_audio), key="warn_mute")
        settings.mute_audio = mute
        beacon.set_mute(mute)
        st.session_state.live_monitor.update_runtime_options(mute_audio=mute)

        cooldown = st.slider(
            "Alert Cooldown (seconds)",
            min_value=1.0,
            max_value=15.0,
            value=float(beacon.cooldown_sec),
            step=0.5,
        )
        beacon.set_cooldown(cooldown)
        st.session_state.risk_engine.config.alert_cooldown_sec = cooldown

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Reset Beacon State", use_container_width=True):
                beacon.reset()
                st.rerun()
        with c2:
            if st.button("Test Local Alert Tone", use_container_width=True):
                from modules.warning_system import play_local_beep_async

                played = play_local_beep_async("HIGH", mute=mute)
                if played:
                    st.success("Triggered test alert tone (no fake risk event logged).")
                else:
                    st.info("Beacon audio is currently muted.")
        st.markdown("</div>", unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Beacon State", beacon.state_info["color_name"], beacon.state_info["headline"], accent_hex=THEME_COLORS.get(beacon.current_level, "#22C55E"))
    with k2:
        render_kpi_card("Total Activations", str(beacon.total_activations), "Session MEDIUM/HIGH triggers", accent_hex="#EF4444")
    with k3:
        render_kpi_card("Audio Status", "MUTED" if beacon.mute else "ENABLED", "Optional local speaker alert")

    st.subheader("Session Warning Activation History")
    if not beacon.history:
        st.info("No warning activations have occurred yet in this session.")
    else:
        hist_df = pd.DataFrame([w.__dict__ for w in beacon.history])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
