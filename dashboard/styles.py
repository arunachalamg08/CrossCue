"""Custom Dark Navy UI Styling and Helper Components for CrossCue."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, SUBTITLE, TAGLINE, THEME_COLORS


def inject_custom_css() -> None:
    """Apply CrossCue's dark-navy theme, typography, and card styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS['bg_primary']};
            color: {THEME_COLORS['text_primary']};
        }}
        [data-testid="stSidebar"] {{
            background-color: {THEME_COLORS['bg_secondary']};
            border-right: 1px solid {THEME_COLORS['border']};
        }}
        [data-testid="stSidebar"] * {{
            color: {THEME_COLORS['text_primary']};
        }}
        .cc-header {{
            background: linear-gradient(120deg, #111B33 0%, #17274D 65%, #1E3263 100%);
            border: 1px solid {THEME_COLORS['border']};
            border-radius: 14px;
            padding: 18px 24px;
            margin-bottom: 18px;
        }}
        .cc-brand {{
            font-size: 28px;
            font-weight: 800;
            letter-spacing: 1.5px;
            color: #F8FAFC;
            margin: 0;
        }}
        .cc-tagline {{
            font-size: 14px;
            color: #38BDF8;
            font-weight: 600;
            margin-top: 2px;
        }}
        .cc-subtitle {{
            font-size: 13px;
            color: #CBD5E1;
            margin-top: 4px;
        }}
        .cc-card {{
            background-color: {THEME_COLORS['bg_card']};
            border: 1px solid {THEME_COLORS['border']};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }}
        .cc-kpi-label {{
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            color: {THEME_COLORS['text_secondary']};
            font-weight: 700;
        }}
        .cc-kpi-value {{
            font-size: 28px;
            font-weight: 800;
            color: {THEME_COLORS['text_primary']};
            margin-top: 4px;
        }}
        .cc-kpi-sub {{
            font-size: 12px;
            color: {THEME_COLORS['text_secondary']};
            margin-top: 2px;
        }}
        .cc-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
        }}
        .stButton > button {{
            border-radius: 8px;
            font-weight: 600;
        }}
        div[data-testid="stMetric"] {{
            background-color: {THEME_COLORS['bg_card']};
            border: 1px solid {THEME_COLORS['border']};
            border-radius: 10px;
            padding: 12px 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_banner(active_page: str) -> None:
    """Render top brand banner with active page indicator."""
    st.markdown(
        f"""
        <div class="cc-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <div class="cc-brand">{APP_NAME}</div>
                    <div class="cc-tagline">{TAGLINE}</div>
                    <div class="cc-subtitle">{SUBTITLE}</div>
                </div>
                <div style="text-align:right;">
                    <span class="cc-badge" style="background:#38BDF822; color:#38BDF8; border:1px solid #38BDF8;">
                        {active_page}
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent_hex: str = "#38BDF8") -> None:
    """Render a clean KPI card inside a Streamlit column."""
    st.markdown(
        f"""
        <div class="cc-card" style="border-left: 4px solid {accent_hex};">
            <div class="cc-kpi-label">{label}</div>
            <div class="cc-kpi-value" style="color:{accent_hex if accent_hex != '#38BDF8' else '#F8FAFC'};">{value}</div>
            <div class="cc-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_level: str) -> str:
    """Return colored pill HTML for LOW, MEDIUM, or HIGH."""
    color = THEME_COLORS.get(risk_level, "#94A3B8")
    return (
        f'<span class="cc-badge" style="background:{color}22; color:{color}; '
        f'border:1px solid {color};">{risk_level}</span>'
    )
