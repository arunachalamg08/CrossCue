"""Event History SQLite Browser and Exporter for CrossCue."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from dashboard.styles import render_kpi_card


def render_event_history() -> None:
    """Render filterable SQLite predicted conflict event history with CSV export."""
    db = st.session_state.db
    summary = db.get_summary_counts()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Logged Events", str(summary["total_events"]), "SQLite persistent store")
    with k2:
        render_kpi_card("HIGH Risk Events", str(summary["high_events"]), "Critical predicted conflicts", accent_hex="#EF4444")
    with k3:
        render_kpi_card("MEDIUM Risk Events", str(summary["medium_events"]), "Developing conflicts", accent_hex="#F59E0B")
    with k4:
        render_kpi_card("Warnings Triggered", str(summary["warnings_activated"]), "Beacon activations", accent_hex="#22C55E")

    with st.expander("Filter Events", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            use_date_filter = st.checkbox("Filter by Date Range", value=False)
            if use_date_filter:
                start_d = st.date_input("Start Date", value=date.today() - timedelta(days=7))
                end_d = st.date_input("End Date", value=date.today())
                start_str = start_d.isoformat()
                end_str = end_d.isoformat()
            else:
                start_str = None
                end_str = None
        with f2:
            sev_filter = st.multiselect(
                "Risk Severity",
                options=["HIGH", "MEDIUM", "LOW"],
                default=["HIGH", "MEDIUM", "LOW"],
            )
        with f3:
            veh_filter = st.multiselect(
                "Vehicle Class",
                options=["motorcycle", "bicycle", "car", "bus", "truck"],
                default=["motorcycle", "bicycle", "car", "bus", "truck"],
            )
        with f4:
            sources = ["All"] + db.list_video_sources()
            source_sel = st.selectbox("Video Source", options=sources, index=0)

    df = db.query_events(
        start_date=start_str,
        end_date=end_str,
        risk_levels=sev_filter or None,
        vehicle_classes=veh_filter or None,
        video_source=source_sel,
        limit=2000,
    )

    a1, a2, a3 = st.columns([1.2, 1.0, 1.0])
    with a1:
        st.caption(f"Showing **{len(df)}** matching event(s) from SQLite.")
    with a2:
        st.download_button(
            "Export Filtered Events (CSV)",
            data=db.dataframe_to_csv_bytes(df),
            file_name="crosscue_filtered_events.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=df.empty,
        )
    with a3:
        if st.button("Clear All Logged Events", use_container_width=True):
            st.session_state.confirm_clear_db = True

    if st.session_state.get("confirm_clear_db", False):
        st.warning("Are you sure you want to permanently delete all stored events from SQLite?")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Yes, Delete All Events", type="primary"):
                removed = db.clear_all_events()
                st.session_state.confirm_clear_db = False
                st.success(f"Removed {removed} event(s) from database.")
                st.rerun()
        with c2:
            if st.button("Cancel"):
                st.session_state.confirm_clear_db = False
                st.rerun()

    if df.empty:
        st.info("No matching risk events found in SQLite.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
