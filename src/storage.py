"""
SQLite WAL State Store and Idempotency Lock Manager.
Guarantees At-Most-Once execution invariants for financial recovery actions.
"""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path("data/state.db")

# A PENDING lock older than this is treated as abandoned (the process crashed
# mid-payment) and stops blocking. 15 minutes is far longer than one decision
# takes, so a live attempt is never expired by mistake.
DEFAULT_LOCK_TTL_SECONDS = 15 * 60


class StateStore:
    """
    Thread-safe SQLite WAL state store with strict primary-key idempotency locking.
    """

    def __init__(self, db_path: Path = DEFAULT_DB_PATH, lock_ttl_seconds: int = DEFAULT_LOCK_TTL_SECONDS):
        self.db_path = Path(db_path)
        self.lock_ttl_seconds = lock_ttl_seconds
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
            # Migration for databases created before per-payment locking existed.
            cols = {r[1] for r in conn.execute("PRAGMA table_info(idempotency_locks);")}
            if "retry_count" not in cols:
                conn.execute("ALTER TABLE idempotency_locks ADD COLUMN retry_count INTEGER;")
            # One live lock per (payment, attempt number): a redelivered failure for the
            # same attempt collides here even if it carries a new event_id. EXPIRED locks
            # (abandoned after a crash) are excluded so the attempt can be retried.
            # Old rows have NULL retry_count, which SQLite treats as distinct.
            conn.execute("DROP INDEX IF EXISTS uq_idem_tx_attempt;")  # pre-timeout version
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_idem_tx_attempt_live "
                "ON idempotency_locks(transaction_id, retry_count) WHERE status != 'EXPIRED';"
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

    def try_acquire_lock(
        self, event_id: str, transaction_id: str, retry_count: Optional[int] = None
    ) -> Optional[str]:
        """
        Atomically tries to lock this event for processing.

        Returns None if the lock was acquired, otherwise the reason it was refused:
          - "DUPLICATE_EVENT_ID":  this event_id was already processed.
          - "DUPLICATE_ATTEMPT":   same transaction_id and retry_count under another
                                   event_id (a redelivery of the same failure).
          - "ALREADY_RECOVERED":   an earlier attempt for this payment succeeded.
          - "ATTEMPT_IN_FLIGHT":   an earlier attempt for this payment is still PENDING.

        A genuinely new attempt (higher retry_count after an unsuccessful one) is allowed.
        A PENDING lock older than lock_ttl_seconds is marked EXPIRED first, so a crash
        mid-payment never blocks that payment forever.
        Pass retry_count=None to lock on event_id only (legacy behaviour).
        """
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        cutoff = (now_dt - timedelta(seconds=self.lock_ttl_seconds)).isoformat()
        conn = self._get_connection()
        try:
            # BEGIN IMMEDIATE takes the write lock up front, so the check and the
            # insert below cannot interleave with another writer.
            conn.execute("BEGIN IMMEDIATE;")
            # 0. Expire abandoned locks for this payment (ISO-8601 UTC strings sort by time).
            conn.execute(
                """
                UPDATE idempotency_locks SET status = 'EXPIRED', updated_at = ?
                WHERE (transaction_id = ? OR event_id = ?) AND status = 'PENDING' AND locked_at < ?;
                """,
                (now, transaction_id, event_id, cutoff),
            )
            # Checks run in order, so the most specific reason is reported.
            existing = conn.execute(
                "SELECT status FROM idempotency_locks WHERE event_id = ?;", (event_id,)
            ).fetchone()
            if existing is not None and existing["status"] != "EXPIRED":
                conn.rollback()
                return "DUPLICATE_EVENT_ID"
            if retry_count is not None:
                row = conn.execute(
                    """
                    SELECT status FROM idempotency_locks
                    WHERE transaction_id = ? AND event_id != ?
                      AND status IN ('COMPLETED', 'PENDING')
                    ORDER BY status = 'COMPLETED' DESC
                    LIMIT 1;
                    """,
                    (transaction_id, event_id),
                ).fetchone()
                if row is not None:
                    conn.rollback()
                    return "ALREADY_RECOVERED" if row["status"] == "COMPLETED" else "ATTEMPT_IN_FLIGHT"
            if existing is not None:
                # Same event, but its earlier attempt was abandoned: take the lock again.
                conn.execute(
                    """
                    UPDATE idempotency_locks
                    SET status = 'PENDING', transaction_id = ?, retry_count = ?, locked_at = ?, updated_at = ?
                    WHERE event_id = ?;
                    """,
                    (transaction_id, retry_count, now, now, event_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO idempotency_locks
                        (event_id, transaction_id, retry_count, status, locked_at, updated_at)
                    VALUES (?, ?, ?, 'PENDING', ?, ?);
                    """,
                    (event_id, transaction_id, retry_count, now, now),
                )
            conn.commit()
            return None
        except sqlite3.IntegrityError:
            conn.rollback()
            # event_id was checked above, so only the (transaction_id, retry_count)
            # unique index can fire here.
            return "DUPLICATE_ATTEMPT"
        except Exception:
            conn.rollback()
            raise

    def acquire_idempotency_lock(
        self, event_id: str, transaction_id: str, retry_count: Optional[int] = None
    ) -> bool:
        """True if the lock was acquired. See try_acquire_lock for the rules."""
        return self.try_acquire_lock(event_id, transaction_id, retry_count) is None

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
            "SELECT event_id, transaction_id, retry_count, status, locked_at, updated_at "
            "FROM idempotency_locks ORDER BY locked_at DESC;"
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
