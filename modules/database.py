"""SQLite Database and Event Logging Module for CrossCue.

Provides persistent storage of predicted pedestrian-vehicle crossing conflict
events, deduplication against repeated frame processing, multi-criteria filtering,
and CSV export.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from config import DB_PATH


class DatabaseManager:
    """Thread-safe SQLite manager for CrossCue predicted risk events."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    video_source TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    video_time_sec REAL NOT NULL,
                    pedestrian_track_id INTEGER NOT NULL,
                    vehicle_track_id INTEGER NOT NULL,
                    vehicle_class TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    estimated_ttc_sec REAL,
                    estimated_pet_sec REAL,
                    conflict_x_norm REAL NOT NULL,
                    conflict_y_norm REAL NOT NULL,
                    conflict_x_px INTEGER NOT NULL,
                    conflict_y_px INTEGER NOT NULL,
                    warning_activated INTEGER NOT NULL DEFAULT 0,
                    explanation TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_risk_events_ts
                ON risk_events (timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_risk_events_pair
                ON risk_events (video_source, pedestrian_track_id, vehicle_track_id)
                """
            )
            conn.commit()

    def log_event(
        self,
        video_source: str,
        frame_idx: int,
        video_time_sec: float,
        pedestrian_track_id: int,
        vehicle_track_id: int,
        vehicle_class: str,
        risk_level: str,
        risk_score: float,
        estimated_ttc_sec: Optional[float],
        estimated_pet_sec: Optional[float],
        conflict_location_norm: Sequence[float],
        conflict_location_px: Sequence[int],
        warning_activated: bool,
        explanation: str,
        timestamp_iso: Optional[str] = None,
        dedup_video_window_sec: float = 3.0,
        qualifying_only: bool = True,
    ) -> Optional[int]:
        """Insert a qualifying predicted conflict event if not duplicated."""
        norm_level = str(risk_level).upper().strip()
        if qualifying_only and norm_level not in ("MEDIUM", "HIGH"):
            return None

        ts = timestamp_iso or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cx_norm = float(conflict_location_norm[0])
        cy_norm = float(conflict_location_norm[1])
        cx_px = int(conflict_location_px[0])
        cy_px = int(conflict_location_px[1])

        with self._connect() as conn:
            # Prevent duplicate entries caused by re-processing the same frame or rapid repeated frames
            dup = conn.execute(
                """
                SELECT id FROM risk_events
                WHERE video_source = ?
                  AND pedestrian_track_id = ?
                  AND vehicle_track_id = ?
                  AND (
                      (frame_idx = ? AND timestamp = ?)
                      OR (risk_level = ? AND ABS(video_time_sec - ?) < ? AND substr(timestamp, 1, 10) = substr(?, 1, 10))
                  )
                LIMIT 1
                """,
                (
                    video_source,
                    int(pedestrian_track_id),
                    int(vehicle_track_id),
                    int(frame_idx),
                    ts,
                    norm_level,
                    float(video_time_sec),
                    float(dedup_video_window_sec),
                    ts,
                ),
            ).fetchone()
            if dup is not None:
                return None

            cur = conn.execute(
                """
                INSERT INTO risk_events (
                    timestamp, video_source, frame_idx, video_time_sec,
                    pedestrian_track_id, vehicle_track_id, vehicle_class,
                    risk_level, risk_score, estimated_ttc_sec, estimated_pet_sec,
                    conflict_x_norm, conflict_y_norm, conflict_x_px, conflict_y_px,
                    warning_activated, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    video_source,
                    int(frame_idx),
                    round(float(video_time_sec), 3),
                    int(pedestrian_track_id),
                    int(vehicle_track_id),
                    str(vehicle_class),
                    str(risk_level),
                    round(float(risk_score), 4),
                    round(float(estimated_ttc_sec), 3) if estimated_ttc_sec is not None else None,
                    round(float(estimated_pet_sec), 3) if estimated_pet_sec is not None else None,
                    round(cx_norm, 4),
                    round(cy_norm, 4),
                    cx_px,
                    cy_px,
                    1 if warning_activated else 0,
                    explanation,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def query_events(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        risk_levels: Optional[List[str]] = None,
        vehicle_classes: Optional[List[str]] = None,
        video_source: Optional[str] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Retrieve filtered risk events ordered newest-first."""
        clauses: List[str] = []
        params: List[Any] = []

        if start_date:
            clauses.append("substr(timestamp, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(timestamp, 1, 10) <= ?")
            params.append(end_date)
        if risk_levels:
            placeholders = ",".join(["?"] * len(risk_levels))
            clauses.append(f"risk_level IN ({placeholders})")
            params.extend(risk_levels)
        if vehicle_classes:
            placeholders = ",".join(["?"] * len(vehicle_classes))
            clauses.append(f"vehicle_class IN ({placeholders})")
            params.extend(vehicle_classes)
        if video_source and video_source != "All":
            clauses.append("video_source = ?")
            params.append(video_source)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT
                id AS event_id,
                timestamp,
                video_source,
                frame_idx,
                video_time_sec,
                pedestrian_track_id,
                vehicle_track_id,
                vehicle_class,
                risk_level,
                risk_score,
                estimated_ttc_sec,
                estimated_pet_sec,
                conflict_x_norm,
                conflict_y_norm,
                conflict_x_px,
                conflict_y_px,
                warning_activated,
                explanation
            FROM risk_events
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(int(limit))

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def get_summary_counts(self) -> Dict[str, int]:
        """Return aggregate counts across all stored predicted risk events."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN risk_level = 'LOW' THEN 1 ELSE 0 END) AS low_events,
                    SUM(CASE WHEN risk_level = 'MEDIUM' THEN 1 ELSE 0 END) AS medium_events,
                    SUM(CASE WHEN risk_level = 'HIGH' THEN 1 ELSE 0 END) AS high_events,
                    SUM(CASE WHEN warning_activated = 1 THEN 1 ELSE 0 END) AS warnings_activated
                FROM risk_events
                """
            ).fetchone()
        return {
            "total_events": int(row["total_events"] or 0),
            "low_events": int(row["low_events"] or 0),
            "medium_events": int(row["medium_events"] or 0),
            "high_events": int(row["high_events"] or 0),
            "warnings_activated": int(row["warnings_activated"] or 0),
        }

    def list_video_sources(self) -> List[str]:
        """List distinct video source names present in the event database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT video_source FROM risk_events ORDER BY video_source"
            ).fetchall()
        return [r["video_source"] for r in rows]

    def clear_all_events(self) -> int:
        """Delete all stored events and return count removed."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM risk_events")
            conn.commit()
            return int(cur.rowcount)

    @staticmethod
    def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
        """Serialize an event DataFrame to UTF-8 CSV bytes for download."""
        return df.to_csv(index=False).encode("utf-8")
