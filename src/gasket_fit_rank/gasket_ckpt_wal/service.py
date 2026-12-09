"""SQLite WAL ledger for EPDM gasket selection policy versions, checkpoints, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from typing import Any

from gasket_fit_rank.gasket_ckpt_wal.contracts import (
    BatchCommitRecord,
    CheckpointRecord,
    CommitResult,
    GasketPolicyRecord,
    PolicyConflictError,
    RetractionRecord,
    RollbackResult,
    StalePolicyError,
)


def compute_payload_digest(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest for idempotent batch commit checks."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class GasketCkptWalService:
    """Manages versioned ranking policies, checkpoints, idempotent commits, and rollbacks."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS gasket_policies (
                version_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                learning_rate REAL NOT NULL, lr_decay REAL NOT NULL,
                max_grad_norm REAL NOT NULL, min_scale_floor REAL NOT NULL,
                weights_json TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 0,
                frozen INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gasket_batches (
                batch_id TEXT PRIMARY KEY, policy_version TEXT NOT NULL,
                policy_revision INTEGER NOT NULL, payload_digest TEXT NOT NULL,
                valid_queries INTEGER NOT NULL, quarantined_count INTEGER NOT NULL,
                frozen INTEGER NOT NULL DEFAULT 0, retracted INTEGER NOT NULL DEFAULT 0,
                committed_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gasket_checkpoints (
                checkpoint_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
                policy_version TEXT NOT NULL, policy_revision INTEGER NOT NULL,
                step_index INTEGER NOT NULL, weights_json TEXT NOT NULL,
                mean_loss REAL NOT NULL, frozen INTEGER NOT NULL DEFAULT 0,
                created_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS retraction_events (
                retraction_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
                reason TEXT NOT NULL, frozen_checkpoints INTEGER NOT NULL,
                retracted_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reconcile_journal (
                entry_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,
                policy_version TEXT NOT NULL, status TEXT NOT NULL,
                summary_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL
            );
            """
        )

    def _row_to_policy(self, row: sqlite3.Row) -> GasketPolicyRecord:
        w = json.loads(row["weights_json"])
        return GasketPolicyRecord(
            version_id=row["version_id"],
            revision=int(row["revision"]),
            learning_rate=float(row["learning_rate"]),
            lr_decay=float(row["lr_decay"]),
            max_grad_norm=float(row["max_grad_norm"]),
            min_scale_floor=float(row["min_scale_floor"]),
            weights=(float(w[0]), float(w[1]), float(w[2]), float(w[3])),
            is_active=bool(row["is_active"]),
            frozen=bool(row["frozen"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def ensure_default_policy(
        self,
        version_id: str = "v1.0.0",
        weights: tuple[float, float, float, float] = (0.45, -0.35, 0.30, 0.25),
        learning_rate: float = 0.08,
        lr_decay: float = 0.02,
        max_grad_norm: float = 2.5,
        min_scale_floor: float = 1e-6,
    ) -> GasketPolicyRecord:
        """Return active policy or seed the initial default version if ledger is empty."""
        row = self._conn.execute("SELECT * FROM gasket_policies WHERE is_active = 1 LIMIT 1").fetchone()
        if row is not None:
            return self._row_to_policy(row)
        return self.register_policy(
            version_id, weights, learning_rate, lr_decay, max_grad_norm, min_scale_floor, True
        )

    def register_policy(
        self,
        version_id: str,
        weights: tuple[float, float, float, float],
        learning_rate: float = 0.08,
        lr_decay: float = 0.02,
        max_grad_norm: float = 2.5,
        min_scale_floor: float = 1e-6,
        activate: bool = True,
    ) -> GasketPolicyRecord:
        """Create or update a ranking policy version inside an immediate transaction."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            max_rev_row = self._conn.execute("SELECT COALESCE(MAX(revision), 0) AS m FROM gasket_policies").fetchone()
            next_rev = int(max_rev_row["m"]) + 1
            if activate:
                self._conn.execute("UPDATE gasket_policies SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                """INSERT INTO gasket_policies (
                    version_id, revision, learning_rate, lr_decay, max_grad_norm,
                    min_scale_floor, weights_json, is_active, frozen, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(version_id) DO UPDATE SET
                    revision = excluded.revision, learning_rate = excluded.learning_rate,
                    lr_decay = excluded.lr_decay, max_grad_norm = excluded.max_grad_norm,
                    min_scale_floor = excluded.min_scale_floor, weights_json = excluded.weights_json,
                    is_active = excluded.is_active, frozen = 0""",
                (
                    version_id, next_rev, float(learning_rate), float(lr_decay),
                    float(max_grad_norm), float(min_scale_floor),
                    json.dumps([float(x) for x in weights]), 1 if activate else 0, now_ms,
                ),
            )
            row = self._conn.execute("SELECT * FROM gasket_policies WHERE version_id = ?", (version_id,)).fetchone()
            self._conn.execute("COMMIT;")
            return self._row_to_policy(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_active_policy(self) -> GasketPolicyRecord:
        """Return the currently active policy record or raise StalePolicyError."""
        row = self._conn.execute("SELECT * FROM gasket_policies WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise StalePolicyError("no active gasket policy registered")
        return self._row_to_policy(row)

    def assert_policy_current(self, version_id: str, expected_revision: int | None = None) -> GasketPolicyRecord:
        """Verify that version_id is active, unfrozen, and matches expected_revision."""
        active = self.get_active_policy()
        if active.frozen:
            raise StalePolicyError(f"active policy {active.version_id} is frozen")
        if active.version_id != version_id:
            raise StalePolicyError(f"stale policy version {version_id}; active is {active.version_id}")
        if expected_revision is not None and active.revision != expected_revision:
            raise PolicyConflictError(
                f"policy revision conflict: expected {expected_revision}, actual {active.revision}"
            )
        return active

    def commit_batch_checkpoint(
        self,
        batch_id: str,
        policy_version: str,
        expected_revision: int,
        payload_digest: str,
        valid_queries: int,
        quarantined_count: int,
        step_index: int,
        new_weights: tuple[float, float, float, float],
        mean_loss: float,
    ) -> CommitResult:
        """Idempotently persist batch commit and new weight checkpoint with optimistic locking."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM gasket_batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise PolicyConflictError(f"batch_id {batch_id} already committed with a different payload digest")
                ckpt = self._conn.execute(
                    "SELECT * FROM gasket_checkpoints WHERE batch_id = ? ORDER BY created_at_ms DESC LIMIT 1",
                    (batch_id,),
                ).fetchone()
                self._conn.execute("COMMIT;")
                w = json.loads(ckpt["weights_json"]) if ckpt else list(new_weights)
                return CommitResult(
                    "deduplicated", True, batch_id, existing["policy_version"],
                    int(existing["policy_revision"]), ckpt["checkpoint_id"] if ckpt else "",
                    (float(w[0]), float(w[1]), float(w[2]), float(w[3])),
                )

            policy_row = self._conn.execute("SELECT * FROM gasket_policies WHERE is_active = 1 LIMIT 1").fetchone()
            if policy_row is None:
                raise StalePolicyError("no active policy available for commit")
            if int(policy_row["frozen"]) == 1:
                raise StalePolicyError(f"policy {policy_row['version_id']} is frozen")
            if policy_row["version_id"] != policy_version:
                raise StalePolicyError(f"stale policy {policy_version}; active policy is {policy_row['version_id']}")
            if int(policy_row["revision"]) != expected_revision:
                raise PolicyConflictError(
                    f"optimistic revision mismatch: expected {expected_revision}, got {policy_row['revision']}"
                )

            next_rev = int(policy_row["revision"]) + 1
            ckpt_id = f"ckpt-{batch_id}-r{next_rev}"
            weights_json = json.dumps([float(x) for x in new_weights])

            self._conn.execute(
                """INSERT INTO gasket_batches (
                    batch_id, policy_version, policy_revision, payload_digest,
                    valid_queries, quarantined_count, frozen, retracted, committed_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?)""",
                (batch_id, policy_version, next_rev, payload_digest, valid_queries, quarantined_count, now_ms),
            )
            self._conn.execute(
                """INSERT INTO gasket_checkpoints (
                    checkpoint_id, batch_id, policy_version, policy_revision,
                    step_index, weights_json, mean_loss, frozen, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                (ckpt_id, batch_id, policy_version, next_rev, step_index, weights_json, float(mean_loss), now_ms),
            )
            self._conn.execute(
                "UPDATE gasket_policies SET revision = ?, weights_json = ? WHERE version_id = ?",
                (next_rev, weights_json, policy_version),
            )
            self._conn.execute("COMMIT;")
            return CommitResult("committed", False, batch_id, policy_version, next_rev, ckpt_id, new_weights)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_policy(self, target_version: str, expected_revision: int | None = None) -> RollbackResult:
        """Roll back to target_version and freeze all batches/checkpoints from superseded policies."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            active_row = self._conn.execute(
                "SELECT * FROM gasket_policies WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if active_row is None:
                raise StalePolicyError("no active policy to roll back from")
            if expected_revision is not None and int(active_row["revision"]) != expected_revision:
                raise PolicyConflictError(
                    f"rollback revision mismatch: expected {expected_revision}, actual {active_row['revision']}"
                )
            target_row = self._conn.execute(
                "SELECT * FROM gasket_policies WHERE version_id = ?", (target_version,)
            ).fetchone()
            if target_row is None:
                raise StalePolicyError(f"target policy version {target_version} does not exist")

            superseded_cur = self._conn.execute(
                "UPDATE gasket_batches SET frozen = 1 WHERE policy_version != ? AND frozen = 0",
                (target_version,),
            )
            ckpt_cur = self._conn.execute(
                "UPDATE gasket_checkpoints SET frozen = 1 WHERE policy_version != ? AND frozen = 0",
                (target_version,),
            )
            new_rev = max(int(active_row["revision"]), int(target_row["revision"])) + 1
            self._conn.execute("UPDATE gasket_policies SET is_active = 0 WHERE is_active = 1")
            self._conn.execute(
                "UPDATE gasket_policies SET is_active = 1, frozen = 0, revision = ? WHERE version_id = ?",
                (new_rev, target_version),
            )
            w = json.loads(target_row["weights_json"])
            restored = (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
            self._conn.execute("COMMIT;")
            return RollbackResult(
                target_version=target_version,
                new_revision=new_rev,
                restored_weights=restored,
                frozen_batches=superseded_cur.rowcount,
                frozen_checkpoints=ckpt_cur.rowcount,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def retract_batch(self, batch_id: str, reason: str = "late_correction") -> RetractionRecord:
        """Retract a committed batch and cascade-freeze dependent checkpoints."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            batch_row = self._conn.execute(
                "SELECT * FROM gasket_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if batch_row is None:
                raise StalePolicyError(f"batch_id {batch_id} not found for retraction")
            self._conn.execute(
                "UPDATE gasket_batches SET retracted = 1, frozen = 1 WHERE batch_id = ?", (batch_id,)
            )
            ckpt_cur = self._conn.execute(
                """
                UPDATE gasket_checkpoints SET frozen = 1
                WHERE batch_id = ? OR (policy_version = ? AND created_at_ms >= ?)
                """,
                (batch_id, batch_row["policy_version"], int(batch_row["committed_at_ms"])),
            )
            retraction_id = f"ret-{batch_id}-{now_ms}"
            self._conn.execute(
                """
                INSERT INTO retraction_events (retraction_id, batch_id, reason, frozen_checkpoints, retracted_at_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (retraction_id, batch_id, reason, ckpt_cur.rowcount, now_ms),
            )
            self._conn.execute("COMMIT;")
            return RetractionRecord(
                retraction_id=retraction_id,
                batch_id=batch_id,
                reason=reason,
                frozen_checkpoints=ckpt_cur.rowcount,
                retracted_at_ms=now_ms,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def append_audit_entry(self, entry_id: str, batch_id: str, policy_version: str, status: str, summary: dict[str, Any]) -> None:
        """Persist a reconciliation journal record into SQLite."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO reconcile_journal (entry_id, batch_id, policy_version, status, summary_json, created_at_ms)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (entry_id, batch_id, policy_version, status, json.dumps(summary, ensure_ascii=False), now_ms),
            )
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def list_checkpoints(self, include_frozen: bool = True) -> list[CheckpointRecord]:
        """Return stored checkpoints ordered by creation timestamp descending."""
        sql = "SELECT * FROM gasket_checkpoints"
        if not include_frozen:
            sql += " WHERE frozen = 0"
        sql += " ORDER BY created_at_ms DESC, checkpoint_id DESC"
        rows = self._conn.execute(sql).fetchall()
        out: list[CheckpointRecord] = []
        for r in rows:
            w = json.loads(r["weights_json"])
            out.append(
                CheckpointRecord(
                    checkpoint_id=r["checkpoint_id"],
                    batch_id=r["batch_id"],
                    policy_version=r["policy_version"],
                    policy_revision=int(r["policy_revision"]),
                    step_index=int(r["step_index"]),
                    weights=(float(w[0]), float(w[1]), float(w[2]), float(w[3])),
                    mean_loss=float(r["mean_loss"]),
                    frozen=bool(r["frozen"]),
                    created_at_ms=int(r["created_at_ms"]),
                )
            )
        return out

    def list_audit_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent reconciliation journal entries."""
        rows = self._conn.execute(
            "SELECT * FROM reconcile_journal ORDER BY created_at_ms DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "entry_id": r["entry_id"],
                "batch_id": r["batch_id"],
                "policy_version": r["policy_version"],
                "status": r["status"],
                "summary": json.loads(r["summary_json"]),
                "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]

    def get_batch_record(self, batch_id: str) -> BatchCommitRecord | None:
        """Fetch a persisted batch commit record by ID."""
        row = self._conn.execute("SELECT * FROM gasket_batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return BatchCommitRecord(
            batch_id=row["batch_id"],
            policy_version=row["policy_version"],
            policy_revision=int(row["policy_revision"]),
            payload_digest=row["payload_digest"],
            valid_queries=int(row["valid_queries"]),
            quarantined_count=int(row["quarantined_count"]),
            frozen=bool(row["frozen"]),
            retracted=bool(row["retracted"]),
            committed_at_ms=int(row["committed_at_ms"]),
        )
