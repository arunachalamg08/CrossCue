"""Virtual Roadside Warning Beacon Module for CrossCue.

Simulates an intelligent roadside pedestrian crossing beacon with GREEN/AMBER/RED
states, activation/deactivation tracking, cooldowns, warning history, flashing
visual support, and optional local Windows/cross-platform audible alerts.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Deque, Dict, List, Optional

from modules.risk_analysis import FrameRiskResult


BEACON_STATES: Dict[str, Dict[str, str]] = {
    "LOW": {
        "color_name": "GREEN",
        "hex": "#22C55E",
        "headline": "LOW RISK - NORMAL CONDITION",
        "subtext": "No predicted crossing conflict.",
    },
    "MEDIUM": {
        "color_name": "AMBER",
        "hex": "#F59E0B",
        "headline": "MEDIUM RISK - CAUTION",
        "subtext": "Potential pedestrian-vehicle conflict developing near crossing.",
    },
    "HIGH": {
        "color_name": "RED",
        "hex": "#EF4444",
        "headline": "HIGH RISK - POTENTIAL CROSSING CONFLICT",
        "subtext": "Immediate caution advised: converging crossing trajectories predicted.",
    },
}


@dataclass
class WarningRecord:
    """Record of a simulated roadside warning beacon activation or escalation."""

    warning_id: int
    timestamp_iso: str
    video_time_sec: float
    risk_level: str
    beacon_color: str
    headline: str
    risk_score: float
    reason: str
    pedestrian_id: Optional[int] = None
    vehicle_id: Optional[int] = None
    vehicle_class: Optional[str] = None


def play_local_beep_async(risk_level: str, mute: bool = False) -> bool:
    """Play a non-blocking local alert tone on Windows when unmuted."""
    if mute or risk_level not in ("MEDIUM", "HIGH"):
        return False

    def _beep() -> None:
        try:
            import winsound

            if risk_level == "HIGH":
                winsound.Beep(1150, 180)
                winsound.Beep(1400, 220)
            else:
                winsound.Beep(820, 150)
        except Exception:
            # Non-Windows or audio device unavailable; fail silently
            pass

    thread = threading.Thread(target=_beep, daemon=True)
    thread.start()
    return True


class VirtualWarningBeacon:
    """Manages roadside beacon state, cooldowns, history, and optional sound."""

    def __init__(self, cooldown_sec: float = 4.0, mute: bool = False) -> None:
        self.cooldown_sec = max(0.5, float(cooldown_sec))
        self.mute = mute
        self.current_level: str = "LOW"
        self.is_active: bool = False
        self.total_activations: int = 0
        self.last_activation_ts: float = -1e9
        self.last_audio_ts: float = -1e9
        self.history: Deque[WarningRecord] = deque(maxlen=250)
        self._next_id: int = 1
        self._flash_phase: bool = False

    def reset(self) -> None:
        """Reset beacon state and history."""
        self.current_level = "LOW"
        self.is_active = False
        self.total_activations = 0
        self.last_activation_ts = -1e9
        self.last_audio_ts = -1e9
        self.history.clear()
        self._next_id = 1
        self._flash_phase = False

    def set_mute(self, mute: bool) -> None:
        self.mute = bool(mute)

    def set_cooldown(self, cooldown_sec: float) -> None:
        self.cooldown_sec = max(0.5, float(cooldown_sec))

    @property
    def state_info(self) -> Dict[str, str]:
        return BEACON_STATES.get(self.current_level, BEACON_STATES["LOW"])

    @property
    def latest_warning(self) -> Optional[WarningRecord]:
        return self.history[0] if self.history else None

    def update(self, risk_result: FrameRiskResult, allow_audio: bool = True) -> Optional[WarningRecord]:
        """Update beacon state from real risk-engine output.

        Returns a WarningRecord if a new activation/escalation occurred.
        """
        new_level = risk_result.overall_risk_level
        self._flash_phase = not self._flash_phase
        sim_ts = risk_result.timestamp_sec
        top = risk_result.highest_risk_pair

        if new_level == "LOW":
            self.current_level = "LOW"
            self.is_active = False
            return None

        should_trigger = False
        if not self.is_active:
            if (sim_ts - self.last_activation_ts) >= self.cooldown_sec or new_level == "HIGH":
                should_trigger = True
        elif new_level == "HIGH" and self.current_level == "MEDIUM":
            should_trigger = True
        elif (sim_ts - self.last_activation_ts) >= self.cooldown_sec * 1.5:
            should_trigger = True

        self.current_level = new_level
        self.is_active = True

        if should_trigger:
            self.last_activation_ts = sim_ts
            self.total_activations += 1
            info = self.state_info
            record = WarningRecord(
                warning_id=self._next_id,
                timestamp_iso=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                video_time_sec=round(sim_ts, 2),
                risk_level=new_level,
                beacon_color=info["color_name"],
                headline=info["headline"],
                risk_score=round(risk_result.overall_score, 3),
                reason=risk_result.summary_explanation,
                pedestrian_id=top.pedestrian_id if top else None,
                vehicle_id=top.vehicle_id if top else None,
                vehicle_class=top.vehicle_class if top else None,
            )
            self._next_id += 1
            self.history.appendleft(record)

            if allow_audio and not self.mute:
                now_wall = time.monotonic()
                if (now_wall - self.last_audio_ts) >= 2.0:
                    self.last_audio_ts = now_wall
                    play_local_beep_async(new_level, mute=self.mute)

            return record
        return None

    def render_html(self, flash_on: Optional[bool] = None) -> str:
        """Render a large, high-visibility HTML roadside warning beacon card for Streamlit."""
        info = self.state_info
        color = info["hex"]
        is_flashing = self._flash_phase if flash_on is None else flash_on
        glow = (
            f"0 0 28px {color}88, inset 0 0 18px {color}33"
            if (self.is_active and is_flashing)
            else f"0 0 10px {color}44"
        )
        badge = "ACTIVE WARNING" if self.is_active else "MONITORING"
        pulse_border = f"3px solid {color}" if self.is_active else f"2px solid {color}88"

        return f"""
        <div style="
            background: linear-gradient(135deg, #0E172D 0%, #162340 100%);
            border: {pulse_border};
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: {glow};
            text-align: center;
            margin-bottom: 10px;
        ">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                <span style="font-size:12px; letter-spacing:1.2px; color:#94A3B8; font-weight:700;">
                    VIRTUAL ROADSIDE BEACON
                </span>
                <span style="
                    background:{color}22; color:{color}; border:1px solid {color};
                    padding:2px 10px; border-radius:999px; font-size:11px; font-weight:700;
                ">{badge}</span>
            </div>
            <div style="display:flex; justify-content:center; gap:14px; margin:8px 0 12px 0;">
                <span style="width:22px; height:22px; border-radius:50%; display:inline-block;
                    background:{'#22C55E' if self.current_level=='LOW' else '#1E293B'};
                    box-shadow:{'0 0 14px #22C55E' if self.current_level=='LOW' else 'none'};"></span>
                <span style="width:22px; height:22px; border-radius:50%; display:inline-block;
                    background:{'#F59E0B' if self.current_level=='MEDIUM' else '#1E293B'};
                    box-shadow:{'0 0 14px #F59E0B' if self.current_level=='MEDIUM' else 'none'};"></span>
                <span style="width:22px; height:22px; border-radius:50%; display:inline-block;
                    background:{'#EF4444' if self.current_level=='HIGH' else '#1E293B'};
                    box-shadow:{'0 0 18px #EF4444' if self.current_level=='HIGH' else 'none'};"></span>
            </div>
            <div style="font-size:19px; font-weight:800; color:{color}; letter-spacing:0.4px;">
                {info['headline']}
            </div>
            <div style="font-size:13px; color:#CBD5E1; margin-top:4px;">
                {info['subtext']}
            </div>
        </div>
        """
