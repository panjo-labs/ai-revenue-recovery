"""
SQLite WAL State Store and Idempotency Lock Manager.
Guarantees At-Most-Once execution invariants for financial recovery actions.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path("data/state.db")


class StateStore:
    """
    Thread-safe SQLite WAL state store with strict primary-key idempotency locking.
    """

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=10.0,
                check_same_thread=False,
            )
            # Enable SQLite Write-Ahead Logging (WAL) and performance pragmas
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return self._local.conn

    @contextmanager
    def transaction(self):
        """Context manager for atomic SQLite transactions."""
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_db(self):
        """Initialize required database schemas and indexes."""
        with self.transaction() as conn:
            # 1. Idempotency Lock Table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS idempotency_locks (
                    event_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    locked_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_idem_tx_id ON idempotency_locks(transaction_id);"
            )

            # 2. Execution & Audit Trail Log Table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    transaction_id TEXT NOT NULL,
                    failure_code TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT NOT NULL,
                    diagnosis_proposal TEXT NOT NULL,
                    policy_decision TEXT NOT NULL,
                    execution_result TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_exec_event_id ON execution_logs(event_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_exec_tx_id ON execution_logs(transaction_id);"
            )

    def acquire_idempotency_lock(self, event_id: str, transaction_id: str) -> bool:
        """
        Atomically acquires a processing lock for the event_id.
        Returns True if lock was acquired (first attempt).
        Returns False if event_id has already been processed or locked (duplicate violation).
        """
        now = datetime.now(timezone.utc).isoformat()
        try:
            with self.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO idempotency_locks (event_id, transaction_id, status, locked_at, updated_at)
                    VALUES (?, ?, 'PENDING', ?, ?);
                    """,
                    (event_id, transaction_id, now, now),
                )
            return True
        except sqlite3.IntegrityError:
            # Duplicate primary key constraint violated
            return False

    def update_idempotency_status(self, event_id: str, status: str):
        """Updates the status of an existing idempotency record (e.g., 'COMPLETED', 'REJECTED')."""
        now = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE idempotency_locks
                SET status = ?, updated_at = ?
                WHERE event_id = ?;
                """,
                (status, now, event_id),
            )

    def is_duplicate(self, event_id: str) -> bool:
        """Checks whether event_id has already been recorded in the lock table."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT 1 FROM idempotency_locks WHERE event_id = ? LIMIT 1;",
            (event_id,),
        )
        return cursor.fetchone() is not None

    def get_idempotency_record(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Fetches the idempotency record for a given event_id."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT event_id, transaction_id, status, locked_at, updated_at FROM idempotency_locks WHERE event_id = ? LIMIT 1;",
            (event_id,),
        )
        row = cursor.fetchone()
        if row:
            return {
                "event_id": row["event_id"],
                "transaction_id": row["transaction_id"],
                "status": row["status"],
                "locked_at": row["locked_at"],
                "updated_at": row["updated_at"],
            }
        return None

    def record_execution(
        self,
        event_id: str,
        transaction_id: str,
        failure_code: str,
        amount: float,
        currency: str,
        diagnosis_proposal: Dict[str, Any],
        policy_decision: Dict[str, Any],
        execution_result: Dict[str, Any],
        status: str,
    ) -> int:
        """
        Persists a full structured audit log entry for compliance and observability.
        """
        now = datetime.now(timezone.utc).isoformat()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO execution_logs (
                    event_id, transaction_id, failure_code, amount, currency,
                    diagnosis_proposal, policy_decision, execution_result, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_id,
                    transaction_id,
                    failure_code,
                    amount,
                    currency,
                    json.dumps(diagnosis_proposal),
                    json.dumps(policy_decision),
                    json.dumps(execution_result),
                    status,
                    now,
                ),
            )
            return cursor.lastrowid or 0

    def get_execution_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieves recent execution logs ordered by most recent."""
        conn = self._get_connection()
        cursor = conn.execute(
            """
            SELECT id, event_id, transaction_id, failure_code, amount, currency,
                   diagnosis_proposal, policy_decision, execution_result, status, created_at
            FROM execution_logs
            ORDER BY id DESC
            LIMIT ?;
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        results = []
        for r in rows:
            results.append(
                {
                    "id": r["id"],
                    "event_id": r["event_id"],
                    "transaction_id": r["transaction_id"],
                    "failure_code": r["failure_code"],
                    "amount": r["amount"],
                    "currency": r["currency"],
                    "diagnosis_proposal": json.loads(r["diagnosis_proposal"]),
                    "policy_decision": json.loads(r["policy_decision"]),
                    "execution_result": json.loads(r["execution_result"]),
                    "status": r["status"],
                    "created_at": r["created_at"],
                }
            )
        return results

    def get_all_locks(self) -> List[Dict[str, Any]]:
        """Retrieves all entries in the idempotency lock table."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT event_id, transaction_id, status, locked_at, updated_at FROM idempotency_locks ORDER BY locked_at DESC;"
        )
        rows = cursor.fetchall()
        return [dict(r) for r in rows]

    def clear_database(self):
        """Clears all records for testing or clean benchmark runs."""
        with self.transaction() as conn:
            conn.execute("DELETE FROM idempotency_locks;")
            conn.execute("DELETE FROM execution_logs;")

    def close(self):
        """Closes the current thread's SQLite connection."""
        if hasattr(self._local, "conn") and self._local.conn is not None:
            try:
                self._local.conn.close()
            except Exception:
                pass
            self._local.conn = None
