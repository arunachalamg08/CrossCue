"""Safety Analytics Module for CrossCue.

Tracks per-session observed detections and predicted crossing conflicts, builds
interactive Plotly visualizations (timeline, severity distribution, road-user
activity, crossing-zone occupancy, image-space hotspot map), and generates
downloadable analytical reports.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from config import THEME_COLORS
from modules.crossing_zone import CrossingZone
from modules.detection import DetectionSummary
from modules.risk_analysis import FrameRiskResult


@dataclass
class FrameAnalyticsPoint:
    """Time-series telemetry record for one analyzed video frame."""

    frame_idx: int
    video_time_sec: float
    wall_time: str
    pedestrians: int
    motorcycles: int
    bicycles: int
    cars: int
    buses: int
    trucks: int
    total_vehicles: int
    pedestrians_in_zone: int
    vehicles_approaching_zone: int
    risk_score: float
    risk_level: str
    warning_active: bool


@dataclass
class SessionMetrics:
    """Aggregated telemetry collected during the active analysis session."""

    total_analyzed_frames: int = 0
    low_risk_frames: int = 0
    medium_risk_frames: int = 0
    high_risk_frames: int = 0
    medium_risk_events: int = 0
    high_risk_events: int = 0
    low_risk_events: int = 0
    total_warning_activations: int = 0
    unique_pedestrians: int = 0
    unique_motorcycles: int = 0
    total_detected_vehicles: int = 0
    timeline: Deque[FrameAnalyticsPoint] = field(default_factory=lambda: deque(maxlen=3600))

    def reset(self) -> None:
        self.total_analyzed_frames = 0
        self.low_risk_frames = 0
        self.medium_risk_frames = 0
        self.high_risk_frames = 0
        self.medium_risk_events = 0
        self.high_risk_events = 0
        self.low_risk_events = 0
        self.total_warning_activations = 0
        self.unique_pedestrians = 0
        self.unique_motorcycles = 0
        self.total_detected_vehicles = 0
        self.timeline.clear()

    def record_frame(
        self,
        det_summary: DetectionSummary,
        risk_result: FrameRiskResult,
        unique_pedestrians: int,
        unique_motorcycles: int,
        unique_vehicles: int,
        warning_activated_count: int,
        logged_events_count_by_level: Dict[str, int],
    ) -> None:
        """Append one processed frame's real observed and predicted metrics."""
        self.total_analyzed_frames += 1
        self.unique_pedestrians = unique_pedestrians
        self.unique_motorcycles = unique_motorcycles
        self.total_detected_vehicles = unique_vehicles
        self.total_warning_activations = warning_activated_count

        if risk_result.overall_risk_level == "HIGH":
            self.high_risk_frames += 1
        elif risk_result.overall_risk_level == "MEDIUM":
            self.medium_risk_frames += 1
        else:
            self.low_risk_frames += 1

        self.low_risk_events += logged_events_count_by_level.get("LOW", 0)
        self.medium_risk_events += logged_events_count_by_level.get("MEDIUM", 0)
        self.high_risk_events += logged_events_count_by_level.get("HIGH", 0)

        self.timeline.append(
            FrameAnalyticsPoint(
                frame_idx=risk_result.frame_idx,
                video_time_sec=round(risk_result.timestamp_sec, 2),
                wall_time=datetime.now().strftime("%H:%M:%S"),
                pedestrians=det_summary.pedestrians,
                motorcycles=det_summary.motorcycles,
                bicycles=det_summary.bicycles,
                cars=det_summary.cars,
                buses=det_summary.buses,
                trucks=det_summary.trucks,
                total_vehicles=det_summary.total_vehicles,
                pedestrians_in_zone=risk_result.pedestrians_in_zone,
                vehicles_approaching_zone=risk_result.vehicles_approaching_zone,
                risk_score=round(risk_result.overall_score, 3),
                risk_level=risk_result.overall_risk_level,
                warning_active=(risk_result.overall_risk_level in ("MEDIUM", "HIGH")),
            )
        )

    def to_dataframe(self) -> pd.DataFrame:
        if not self.timeline:
            return pd.DataFrame(
                columns=[
                    "frame_idx",
                    "video_time_sec",
                    "wall_time",
                    "pedestrians",
                    "motorcycles",
                    "bicycles",
                    "cars",
                    "buses",
                    "trucks",
                    "total_vehicles",
                    "pedestrians_in_zone",
                    "vehicles_approaching_zone",
                    "risk_score",
                    "risk_level",
                    "warning_active",
                ]
            )
        return pd.DataFrame([pt.__dict__ for pt in self.timeline])


def _apply_dark_layout(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=THEME_COLORS["text_primary"], size=15)),
        paper_bgcolor=THEME_COLORS["bg_card"],
        plot_bgcolor=THEME_COLORS["bg_secondary"],
        font=dict(color=THEME_COLORS["text_primary"]),
        xaxis=dict(title=xaxis_title, gridcolor="#1E2E52", zerolinecolor="#24355E"),
        yaxis=dict(title=yaxis_title, gridcolor="#1E2E52", zerolinecolor="#24355E"),
        margin=dict(l=45, r=20, t=48, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_risk_timeline_chart(timeline_df: pd.DataFrame, events_df: Optional[pd.DataFrame] = None) -> go.Figure:
    """Create an interactive timeline of predicted conflict risk score over video time."""
    fig = go.Figure()
    if not timeline_df.empty:
        fig.add_trace(
            go.Scatter(
                x=timeline_df["video_time_sec"],
                y=timeline_df["risk_score"],
                mode="lines+markers",
                name="Predicted Risk Score",
                line=dict(color=THEME_COLORS["accent_blue"], width=2.5),
                marker=dict(
                    size=6,
                    color=[THEME_COLORS.get(lvl, "#38BDF8") for lvl in timeline_df["risk_level"]],
                ),
                hovertemplate="Time: %{x:.2f}s<br>Risk Score: %{y:.2f}<extra></extra>",
            )
        )
        fig.add_hline(y=0.70, line_dash="dash", line_color=THEME_COLORS["HIGH"], annotation_text="HIGH (0.70)")
        fig.add_hline(y=0.40, line_dash="dot", line_color=THEME_COLORS["MEDIUM"], annotation_text="MEDIUM (0.40)")

    if events_df is not None and not events_df.empty:
        fig.add_trace(
            go.Scatter(
                x=events_df["video_time_sec"],
                y=events_df["risk_score"],
                mode="markers",
                name="Logged Conflict Events",
                marker=dict(
                    size=11,
                    symbol="diamond",
                    color=[THEME_COLORS.get(lvl, "#EF4444") for lvl in events_df["risk_level"]],
                    line=dict(color="#FFFFFF", width=1),
                ),
                text=events_df["vehicle_class"],
                hovertemplate="Event @ %{x:.2f}s<br>Score: %{y:.2f}<br>Vehicle: %{text}<extra></extra>",
            )
        )

    fig.update_yaxes(range=[0, 1.05])
    return _apply_dark_layout(
        fig,
        "Predicted Conflict Risk Timeline (Image-Space Heuristic)",
        "Video Time (s)",
        "Risk Score [0-1]",
    )


def build_warning_event_timeline_chart(events_df: pd.DataFrame) -> go.Figure:
    """Plot persisted SQLite warning/conflict events across real wall-clock timestamps."""
    fig = go.Figure()
    if events_df is not None and not events_df.empty:
        ordered = events_df.sort_values("timestamp")
        for lvl in ("MEDIUM", "HIGH"):
            sub = ordered[ordered["risk_level"] == lvl]
            if sub.empty:
                continue
            ttc_vals = [
                f"{v:.2f}s" if pd.notna(v) else "N/A"
                for v in sub["estimated_ttc_sec"]
            ]
            fig.add_trace(
                go.Scatter(
                    x=sub["timestamp"],
                    y=sub["risk_score"],
                    mode="markers+lines",
                    name=f"{lvl} Events ({len(sub)})",
                    line=dict(color=THEME_COLORS.get(lvl, "#F59E0B"), width=1.5, dash="dot"),
                    marker=dict(
                        size=11 if lvl == "HIGH" else 9,
                        symbol="diamond" if lvl == "HIGH" else "circle",
                        color=THEME_COLORS.get(lvl, "#F59E0B"),
                        line=dict(color="#FFFFFF", width=1),
                    ),
                    customdata=list(zip(sub["vehicle_class"], sub["pedestrian_track_id"], sub["vehicle_track_id"], ttc_vals)),
                    hovertemplate=(
                        "Time: %{x}<br>Score: %{y:.2f}<br>"
                        "Vehicle: %{customdata[0]} #%{customdata[2]}<br>"
                        "Ped ID: #%{customdata[1]}<br>Est. TTC: %{customdata[3]}<extra></extra>"
                    ),
                )
            )
        fig.add_hline(y=0.70, line_dash="dash", line_color=THEME_COLORS["HIGH"], annotation_text="HIGH (0.70)")
        fig.add_hline(y=0.40, line_dash="dot", line_color=THEME_COLORS["MEDIUM"], annotation_text="MEDIUM (0.40)")

    fig.update_yaxes(range=[0, 1.05])
    return _apply_dark_layout(
        fig,
        "Warning Event Timeline (Persisted SQLite Records)",
        "Timestamp",
        "Risk Score [0-1]",
    )


def build_severity_distribution_chart(
    low_count: int, medium_count: int, high_count: int, title: str = "Predicted Risk Severity Distribution"
) -> go.Figure:
    """Create a donut chart summarizing LOW, MEDIUM, and HIGH classifications."""
    labels = ["LOW", "MEDIUM", "HIGH"]
    values = [max(0, int(low_count)), max(0, int(medium_count)), max(0, int(high_count))]
    colors = [THEME_COLORS["LOW"], THEME_COLORS["MEDIUM"], THEME_COLORS["HIGH"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color=THEME_COLORS["bg_primary"], width=2)),
                textinfo="label+value+percent",
            )
        ]
    )
    return _apply_dark_layout(fig, title)


def build_activity_chart(timeline_df: pd.DataFrame) -> go.Figure:
    """Plot observed pedestrian, motorcycle, and total vehicle detections over time."""
    fig = go.Figure()
    if not timeline_df.empty:
        fig.add_trace(
            go.Scatter(
                x=timeline_df["video_time_sec"],
                y=timeline_df["pedestrians"],
                name="Pedestrians",
                mode="lines",
                line=dict(color="#38BDF8", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=timeline_df["video_time_sec"],
                y=timeline_df["motorcycles"],
                name="Motorcycles",
                mode="lines",
                line=dict(color="#F59E0B", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=timeline_df["video_time_sec"],
                y=timeline_df["total_vehicles"],
                name="All Vehicles",
                mode="lines",
                line=dict(color="#A78BFA", width=2, dash="dot"),
            )
        )
    return _apply_dark_layout(
        fig,
        "Observed Road-User Detections Over Time",
        "Video Time (s)",
        "Objects Detected per Frame",
    )


def build_crossing_zone_activity_chart(timeline_df: pd.DataFrame) -> go.Figure:
    """Plot pedestrians inside the crossing zone vs vehicles approaching the zone."""
    fig = go.Figure()
    if not timeline_df.empty:
        fig.add_trace(
            go.Bar(
                x=timeline_df["video_time_sec"],
                y=timeline_df["pedestrians_in_zone"],
                name="Pedestrians in Zone",
                marker_color="#22C55E",
            )
        )
        fig.add_trace(
            go.Bar(
                x=timeline_df["video_time_sec"],
                y=timeline_df["vehicles_approaching_zone"],
                name="Vehicles Approaching Zone",
                marker_color="#EF4444",
            )
        )
        fig.update_layout(barmode="group")
    return _apply_dark_layout(
        fig,
        "Virtual Crossing Zone Activity",
        "Video Time (s)",
        "Active Count",
    )


def build_hotspot_chart(
    events_df: pd.DataFrame,
    crossing_zone: CrossingZone,
    reference_frame_rgb: Optional[np.ndarray] = None,
) -> go.Figure:
    """Visualize predicted conflict locations in normalized image space [0..1, 0..1]."""
    fig = go.Figure()

    if reference_frame_rgb is not None and reference_frame_rgb.size > 0:
        pil_img = Image.fromarray(reference_frame_rgb)
        fig.add_layout_image(
            dict(
                source=pil_img,
                xref="x",
                yref="y",
                x=0,
                y=0,
                sizex=1,
                sizey=1,
                sizing="stretch",
                opacity=0.45,
                layer="below",
            )
        )

    # Overlay configured Virtual Crossing Zone polygon
    if crossing_zone.points:
        zx = [p[0] for p in crossing_zone.points] + [crossing_zone.points[0][0]]
        zy = [p[1] for p in crossing_zone.points] + [crossing_zone.points[0][1]]
        fig.add_trace(
            go.Scatter(
                x=zx,
                y=zy,
                mode="lines",
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.14)",
                line=dict(color="#38BDF8", width=2, dash="dash"),
                name="Virtual Crossing Zone",
            )
        )

    if events_df is not None and not events_df.empty:
        # Density contour when enough events exist
        if len(events_df) >= 4:
            fig.add_trace(
                go.Histogram2dContour(
                    x=events_df["conflict_x_norm"],
                    y=events_df["conflict_y_norm"],
                    colorscale=[[0, "rgba(0,0,0,0)"], [0.5, "rgba(245,158,11,0.35)"], [1, "rgba(239,68,68,0.65)"]],
                    showscale=False,
                    name="Conflict Density",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=events_df["conflict_x_norm"],
                y=events_df["conflict_y_norm"],
                mode="markers",
                name="Predicted Conflict Locations",
                marker=dict(
                    size=[10 + 14 * float(s) for s in events_df["risk_score"]],
                    color=[THEME_COLORS.get(lvl, "#F59E0B") for lvl in events_df["risk_level"]],
                    opacity=0.9,
                    line=dict(color="#FFFFFF", width=1.2),
                ),
                text=[
                    f"{row['risk_level']} ({row['risk_score']:.2f}) | {row['vehicle_class']} #{row['vehicle_track_id']} vs Ped #{row['pedestrian_track_id']}"
                    for _, row in events_df.iterrows()
                ],
                hovertemplate="%{text}<br>Image Pos: (%{x:.2f}, %{y:.2f})<extra></extra>",
            )
        )

    fig.update_xaxes(range=[0, 1], constrain="domain")
    fig.update_yaxes(range=[1, 0], scaleanchor="x", scaleratio=0.6)
    return _apply_dark_layout(
        fig,
        "Image-Space Predicted Conflict Hotspots (Not Calibrated Map Coordinates)",
        "Normalized Image X [0-1]",
        "Normalized Image Y [0-1]",
    )


def generate_analysis_report_md(
    metrics: SessionMetrics,
    events_df: pd.DataFrame,
    video_source: str,
    model_name: str,
    device: str,
) -> str:
    """Create a structured Markdown safety report clearly separating observations from predictions."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    high_cnt = int((events_df["risk_level"] == "HIGH").sum()) if not events_df.empty else 0
    med_cnt = int((events_df["risk_level"] == "MEDIUM").sum()) if not events_df.empty else 0
    low_cnt = int((events_df["risk_level"] == "LOW").sum()) if not events_df.empty else 0
    moto_cnt = int((events_df["vehicle_class"] == "motorcycle").sum()) if not events_df.empty else 0

    lines = [
        "# CROSSCUE Safety Analysis Report",
        "",
        f"- **Generated:** {now_str}",
        f"- **Video Source:** {video_source}",
        f"- **Model / Inference Device:** {model_name} on `{device}`",
        "",
        "## 1. Observed Detections & Tracking Summary",
        f"- **Total Analyzed Frames:** {metrics.total_analyzed_frames}",
        f"- **Unique Pedestrians Tracked:** {metrics.unique_pedestrians}",
        f"- **Unique Motorcycles Tracked:** {metrics.unique_motorcycles}",
        f"- **Total Unique Vehicles Tracked:** {metrics.total_detected_vehicles}",
        "",
        "## 2. Predicted Crossing Conflicts (AI Risk Engine)",
        f"- **Total Logged Predicted Conflict Events:** {len(events_df)}",
        f"- **HIGH Risk Predicted Events:** {high_cnt}",
        f"- **MEDIUM Risk Predicted Events:** {med_cnt}",
        f"- **LOW Risk Events:** {low_cnt}",
        f"- **Events Involving Motorcycles:** {moto_cnt}",
        f"- **Virtual Warning Beacon Activations (Session):** {metrics.total_warning_activations}",
        "",
        "> **Important Distinction:** All events above are *predicted crossing-conflict risk events* "
        "derived from uncalibrated image-space trajectory estimates. They are **not** confirmed traffic accidents.",
        "",
        "## 3. Methodological Assumptions & Limitations",
        "- Distances and speeds are computed in normalized image space rather than calibrated real-world meters or km/h.",
        "- TTC and PET values are first-order constant-velocity estimates subject to camera angle and perspective foreshortening.",
        "- Risk scores represent explainable heuristic severity indicators, not validated crash probabilities.",
        "",
        "## 4. Recent Predicted Conflict Events",
    ]

    if events_df.empty:
        lines.append("No MEDIUM or HIGH conflict events recorded for the current filter.")
    else:
        lines.append("| Event ID | Timestamp | Vehicle | Ped ID | Veh ID | Risk | Score | Est. TTC (s) | Warning | Explanation |")
        lines.append("|---:|---|---|---:|---:|---|---:|---:|---|---|")
        for _, row in events_df.head(25).iterrows():
            ttc = f"{row['estimated_ttc_sec']:.2f}" if pd.notna(row["estimated_ttc_sec"]) else "N/A"
            warn = "YES" if int(row["warning_activated"]) == 1 else "NO"
            exp = str(row["explanation"]).replace("|", "/")
            lines.append(
                f"| {int(row['event_id'])} | {row['timestamp']} | {row['vehicle_class']} | "
                f"{int(row['pedestrian_track_id'])} | {int(row['vehicle_track_id'])} | "
                f"{row['risk_level']} | {float(row['risk_score']):.2f} | {ttc} | {warn} | {exp} |"
            )

    return "\n".join(lines)
