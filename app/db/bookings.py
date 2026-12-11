"""SQLite store for transport booking requests, enquiries, and voice call sessions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from app.config import get_settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BookingStore:
    """Thread-safe SQLite store for bookings/enquiries and call session state."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or get_settings().database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    reference_code TEXT UNIQUE NOT NULL,
                    call_sid TEXT,
                    customer_phone TEXT,
                    pickup_location TEXT,
                    delivery_location TEXT,
                    goods_type TEXT,
                    weight_tons REAL,
                    vehicle_type TEXT,
                    preferred_pickup_date TEXT,
                    distance_km REAL,
                    duration_text TEXT,
                    approx_price_inr REAL,
                    enquiry_type TEXT NOT NULL DEFAULT 'standard_quote',
                    status TEXT NOT NULL DEFAULT 'pending approval',
                    notes TEXT DEFAULT '',
                    admin_notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS call_sessions (
                    call_sid TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_booking(
        self,
        *,
        call_sid: Optional[str] = None,
        customer_phone: str = "",
        pickup_location: str = "",
        delivery_location: str = "",
        goods_type: str = "",
        weight_tons: Optional[float] = None,
        vehicle_type: str = "",
        preferred_pickup_date: str = "",
        distance_km: Optional[float] = None,
        duration_text: str = "",
        approx_price_inr: Optional[float] = None,
        enquiry_type: str = "standard_quote",
        notes: str = "",
    ) -> Dict[str, Any]:
        """Insert a new booking request with forced initial status 'pending approval'."""
        now = _utc_now()
        ref = f"KEF-{uuid.uuid4().hex[:6].upper()}"
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO bookings (
                    reference_code, call_sid, customer_phone,
                    pickup_location, delivery_location, goods_type,
                    weight_tons, vehicle_type, preferred_pickup_date,
                    distance_km, duration_text, approx_price_inr,
                    enquiry_type, status, notes, admin_notes,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending approval', ?, '', ?, ?)
                """,
                (
                    ref,
                    call_sid,
                    customer_phone,
                    pickup_location,
                    delivery_location,
                    goods_type,
                    weight_tons,
                    vehicle_type,
                    preferred_pickup_date,
                    distance_km,
                    duration_text,
                    approx_price_inr,
                    enquiry_type,
                    notes,
                    now,
                    now,
                ),
            )
            booking_id = cursor.lastrowid
            conn.commit()
        return self.get_booking(booking_id)  # type: ignore[return-value]

    def get_booking(self, booking_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM bookings WHERE id = ?", (booking_id,)).fetchone()
        return dict(row) if row else None

    def list_bookings(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM bookings WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM bookings ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def update_booking_status(
        self,
        booking_id: int,
        status: str,
        admin_notes: str = "",
    ) -> Optional[Dict[str, Any]]:
        if status not in {"pending approval", "approved", "rejected"}:
            raise ValueError(f"Invalid booking status: {status}")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE bookings
                SET status = ?, admin_notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, admin_notes, now, booking_id),
            )
            conn.commit()
        return self.get_booking(booking_id)

    def get_call_session(self, call_sid: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM call_sessions WHERE call_sid = ?",
                (call_sid,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["state_json"])

    def save_call_session(self, call_sid: str, state: Dict[str, Any]) -> None:
        now = _utc_now()
        payload = json.dumps(state)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO call_sessions (call_sid, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(call_sid) DO UPDATE SET
                    state_json=excluded.state_json,
                    updated_at=excluded.updated_at
                """,
                (call_sid, payload, now),
            )
            conn.commit()
