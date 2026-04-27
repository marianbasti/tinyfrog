import sqlite3
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "dashboard.db"


def init_db():
    """Initialize the database with required tables."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_jobs (
            id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            config TEXT NOT NULL,
            started_at REAL,
            completed_at REAL,
            error TEXT,
            results TEXT
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_presets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            config TEXT NOT NULL,
            created_at REAL,
            is_default INTEGER DEFAULT 0
        )
    """)
    
    conn.commit()
    conn.close()


@contextmanager
def get_connection():
    """Context manager for database connections."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# Training Jobs CRUD
def create_job(job_id: str, status: str, config: Dict[str, Any]) -> None:
    """Create a new training job."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """INSERT INTO training_jobs (id, status, config, started_at)
               VALUES (?, ?, ?, ?)""",
            (job_id, status, json.dumps(config), time.time())
        )
        conn.commit()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Get a training job by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None


def get_all_jobs(limit: int = 50) -> List[Dict[str, Any]]:
    """Get all training jobs, most recent first."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT * FROM training_jobs 
               ORDER BY started_at DESC 
               LIMIT ?""",
            (limit,)
        )
        return [dict(row) for row in cursor.fetchall()]


def update_job_status(job_id: str, status: str, error: Optional[str] = None, results: Optional[Dict] = None) -> None:
    """Update job status and optionally error/results."""
    with get_connection() as conn:
        cursor = conn.cursor()
        if status in ("completed", "failed"):
            cursor.execute(
                """UPDATE training_jobs 
                   SET status = ?, completed_at = ?, error = ?, results = ?
                   WHERE id = ?""",
                (status, time.time(), error, json.dumps(results) if results else None, job_id)
            )
        else:
            cursor.execute(
                """UPDATE training_jobs SET status = ? WHERE id = ?""",
                (status, job_id)
            )
        conn.commit()


def delete_job(job_id: str) -> None:
    """Delete a training job."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM training_jobs WHERE id = ?", (job_id,))
        conn.commit()


def cleanup_old_jobs(max_age_days: int = 7, max_keep: int = 100) -> int:
    """Remove old completed jobs. Returns count of deleted jobs."""
    cutoff = time.time() - (max_age_days * 86400)
    deleted = 0
    
    with get_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute(
            """DELETE FROM training_jobs 
               WHERE status IN ('completed', 'failed')
               AND completed_at < ?""",
            (cutoff,)
        )
        deleted += cursor.rowcount
        
        remaining = cursor.execute(
            """SELECT COUNT(*) FROM training_jobs 
               WHERE status IN ('completed', 'failed')"""
        ).fetchone()[0]
        
        if remaining > max_keep:
            cursor.execute(
                """DELETE FROM training_jobs 
                   WHERE id IN (
                       SELECT id FROM training_jobs 
                       WHERE status IN ('completed', 'failed')
                       ORDER BY completed_at ASC
                       LIMIT ?
                   )""",
                (remaining - max_keep,)
            )
            deleted += cursor.rowcount
        
        conn.commit()
    
    return deleted


# Training Presets CRUD
def create_preset(name: str, config: Dict[str, Any], is_default: bool = False) -> int:
    """Create a new training preset. Returns preset ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        
        if is_default:
            cursor.execute("UPDATE training_presets SET is_default = 0")
        
        cursor.execute(
            """INSERT INTO training_presets (name, config, created_at, is_default)
               VALUES (?, ?, ?, ?)""",
            (name, json.dumps(config), time.time(), 1 if is_default else 0)
        )
        conn.commit()
        return cursor.lastrowid


def get_preset(preset_id: int) -> Optional[Dict[str, Any]]:
    """Get a preset by ID."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM training_presets WHERE id = ?", (preset_id,))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None


def get_all_presets() -> List[Dict[str, Any]]:
    """Get all presets."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM training_presets ORDER BY is_default DESC, name")
        return [dict(row) for row in cursor.fetchall()]


def update_preset(preset_id: int, name: Optional[str] = None, config: Optional[Dict] = None, is_default: Optional[bool] = None) -> None:
    """Update preset fields."""
    with get_connection() as conn:
        cursor = conn.cursor()
        updates = []
        params = []
        
        if name is not None:
            updates.append("name = ?")
            params.append(name)
        
        if config is not None:
            updates.append("config = ?")
            params.append(json.dumps(config))
        
        if is_default is not None and is_default:
            cursor.execute("UPDATE training_presets SET is_default = 0")
            updates.append("is_default = 1")
            params.append(1)
        
        if updates:
            params.append(preset_id)
            cursor.execute(f"UPDATE training_presets SET {', '.join(updates)} WHERE id = ?", params)
            conn.commit()


def delete_preset(preset_id: int) -> None:
    """Delete a preset."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM training_presets WHERE id = ?", (preset_id,))
        conn.commit()
