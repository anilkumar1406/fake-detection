"""
Database setup.

Why log predictions at all?
1. Lets the frontend show a "history" of past checks.
2. Gives you real evidence for your report/demo - "here are N reviews
   our system has evaluated" is more convincing than a static screenshot.
3. Standard practice: any real system tracks its own usage/outputs.

SQLite is used because it's a single file (no separate database server
to install/run) - perfect for a self-contained student project.
"""

import sqlite3
from datetime import datetime

DB_PATH = "predictions.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_text TEXT NOT NULL,
            prediction TEXT NOT NULL,       -- 'FAKE' or 'REAL'
            confidence REAL NOT NULL,       -- 0.0 to 1.0
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(review_text: str, prediction: str, confidence: float):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO predictions (review_text, prediction, confidence, created_at) VALUES (?, ?, ?, ?)",
        (review_text, prediction, confidence, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_history(limit: int = 20):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, review_text, prediction, confidence, created_at "
        "FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "review_text": r[1],
            "prediction": r[2],
            "confidence": r[3],
            "created_at": r[4],
        }
        for r in rows
    ]


def get_stats():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*), SUM(CASE WHEN prediction='FAKE' THEN 1 ELSE 0 END) FROM predictions")
    total, fake_count = cursor.fetchone()
    conn.close()
    total = total or 0
    fake_count = fake_count or 0
    return {"total_checked": total, "fake_flagged": fake_count, "real_flagged": total - fake_count}
