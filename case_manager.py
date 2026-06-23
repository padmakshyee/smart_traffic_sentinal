"""
======================================================================
 CASE MANAGER
 SQLite-based case management for traffic violation records.
 Save as: case_manager.py
======================================================================
"""

import os
import sqlite3
from datetime import datetime


DEFAULT_DB_PATH = os.path.join("traffic_output", "traffic_cases.db")


class CaseManager:
    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS violation_cases (
                case_id TEXT PRIMARY KEY,
                created_at TEXT,
                image_name TEXT,
                source_image TEXT,
                evidence_path TEXT,

                violation_type TEXT,
                description TEXT,
                confidence REAL,

                vehicle_type TEXT,
                plate_text TEXT,
                plate_confidence REAL,

                status TEXT,
                reviewed_by TEXT,
                review_notes TEXT,
                reviewed_at TEXT
            )
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_status
            ON violation_cases(status)
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_plate
            ON violation_cases(plate_text)
            """
        )

        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_violation
            ON violation_cases(violation_type)
            """
        )

        conn.commit()
        conn.close()

    def create_case(self, case_data):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            INSERT OR REPLACE INTO violation_cases (
                case_id,
                created_at,
                image_name,
                source_image,
                evidence_path,

                violation_type,
                description,
                confidence,

                vehicle_type,
                plate_text,
                plate_confidence,

                status,
                reviewed_by,
                review_notes,
                reviewed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_data.get("case_id"),
                case_data.get("created_at", datetime.now().isoformat()),
                case_data.get("image_name", ""),
                case_data.get("source_image", ""),
                case_data.get("evidence_path", ""),

                case_data.get("violation_type", ""),
                case_data.get("description", ""),
                float(case_data.get("confidence", 0.0)),

                case_data.get("vehicle_type", ""),
                case_data.get("plate_text", "NOT_READABLE"),
                float(case_data.get("plate_confidence", 0.0)),

                case_data.get("status", "Pending Review"),
                case_data.get("reviewed_by", ""),
                case_data.get("review_notes", ""),
                case_data.get("reviewed_at", "")
            )
        )

        conn.commit()
        conn.close()

    def update_status(self, case_id, status, reviewed_by="", review_notes=""):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            UPDATE violation_cases
            SET status = ?,
                reviewed_by = ?,
                review_notes = ?,
                reviewed_at = ?
            WHERE case_id = ?
            """,
            (
                status,
                reviewed_by,
                review_notes,
                datetime.now().isoformat(),
                case_id
            )
        )

        conn.commit()
        conn.close()

    def get_case(self, case_id):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            SELECT * FROM violation_cases
            WHERE case_id = ?
            """,
            (case_id,)
        )

        row = cur.fetchone()
        conn.close()

        return dict(row) if row else None

    def get_cases(
        self,
        status="All",
        plate_query="",
        violation_type="All",
        limit=500
    ):
        conn = self._connect()
        cur = conn.cursor()

        query = "SELECT * FROM violation_cases WHERE 1=1"
        params = []

        if status and status != "All":
            query += " AND status = ?"
            params.append(status)

        if plate_query:
            query += " AND plate_text LIKE ?"
            params.append(f"%{plate_query}%")

        if violation_type and violation_type != "All":
            query += " AND violation_type = ?"
            params.append(violation_type)

        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cur.execute(query, params)
        rows = cur.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_all_violation_types(self):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            SELECT DISTINCT violation_type
            FROM violation_cases
            WHERE violation_type IS NOT NULL
            AND violation_type != ''
            ORDER BY violation_type
            """
        )

        rows = cur.fetchall()
        conn.close()

        return [row["violation_type"] for row in rows]

    def get_stats(self):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) AS count FROM violation_cases")
        total_cases = cur.fetchone()["count"]

        cur.execute(
            """
            SELECT COUNT(*) AS count
            FROM violation_cases
            WHERE status = 'Pending Review'
            """
        )
        pending = cur.fetchone()["count"]

        cur.execute(
            """
            SELECT COUNT(*) AS count
            FROM violation_cases
            WHERE status = 'Approved'
            """
        )
        approved = cur.fetchone()["count"]

        cur.execute(
            """
            SELECT COUNT(*) AS count
            FROM violation_cases
            WHERE status = 'Rejected'
            """
        )
        rejected = cur.fetchone()["count"]

        cur.execute(
            """
            SELECT COUNT(*) AS count
            FROM violation_cases
            WHERE status = 'Manual Review'
            """
        )
        manual_review = cur.fetchone()["count"]

        cur.execute(
            """
            SELECT violation_type, COUNT(*) AS count
            FROM violation_cases
            GROUP BY violation_type
            ORDER BY count DESC
            """
        )
        by_type_rows = cur.fetchall()

        conn.close()

        return {
            "total_cases": total_cases,
            "pending": pending,
            "approved": approved,
            "rejected": rejected,
            "manual_review": manual_review,
            "by_type": {
                row["violation_type"]: row["count"]
                for row in by_type_rows
            }
        }

    def delete_case(self, case_id):
        conn = self._connect()
        cur = conn.cursor()

        cur.execute(
            """
            DELETE FROM violation_cases
            WHERE case_id = ?
            """,
            (case_id,)
        )

        conn.commit()
        conn.close()