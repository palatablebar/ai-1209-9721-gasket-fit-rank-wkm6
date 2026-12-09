"""Unit tests for gasket_ckpt_wal SQLite WAL ledger, idempotency, locking, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from gasket_fit_rank.gasket_ckpt_wal import (
    GasketCkptWalService,
    PolicyConflictError,
    StalePolicyError,
)
from gasket_fit_rank.gasket_ckpt_wal.service import compute_payload_digest


class TestGasketCkptWal(unittest.TestCase):
    """Tests for SQLite WAL policy ledger, optimistic locks, rollback, and retraction."""

    def setUp(self) -> None:
        self.ledger = GasketCkptWalService(":memory:")
        self.p1 = self.ledger.ensure_default_policy()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_idempotent_replay_deduplicates_without_advancing_revision(self) -> None:
        digest = compute_payload_digest({"batch": "B-IDEM"})
        first = self.ledger.commit_batch_checkpoint(
            "B-IDEM", "v1.0.0", self.p1.revision, digest, 4, 0, 0, (0.46, -0.34, 0.31, 0.24), 0.51
        )
        second = self.ledger.commit_batch_checkpoint(
            "B-IDEM", "v1.0.0", self.p1.revision, digest, 4, 0, 0, (0.46, -0.34, 0.31, 0.24), 0.51
        )
        self.assertFalse(first.deduplicated)
        self.assertTrue(second.deduplicated)
        self.assertEqual(first.policy_revision, second.policy_revision)
        self.assertEqual(self.ledger.get_active_policy().revision, first.policy_revision)

    def test_idempotent_key_with_different_digest_raises_conflict(self) -> None:
        d1 = compute_payload_digest({"batch": "B1", "x": 1})
        d2 = compute_payload_digest({"batch": "B1", "x": 2})
        self.ledger.commit_batch_checkpoint(
            "B-DIFF", "v1.0.0", self.p1.revision, d1, 2, 0, 0, (0.46, -0.35, 0.30, 0.25), 0.4
        )
        with self.assertRaises(PolicyConflictError):
            self.ledger.commit_batch_checkpoint(
                "B-DIFF", "v1.0.0", self.p1.revision + 1, d2, 2, 0, 0, (0.47, -0.35, 0.30, 0.25), 0.4
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        digest = compute_payload_digest({"batch": "B-LOCK"})
        with self.assertRaises(PolicyConflictError):
            self.ledger.commit_batch_checkpoint(
                "B-LOCK", "v1.0.0", self.p1.revision + 99, digest, 3, 0, 0, (0.44, -0.35, 0.30, 0.25), 0.5
            )

    def test_rollback_freezes_superseded_batches_and_restores_policy(self) -> None:
        v2 = self.ledger.register_policy("v2.0.0", weights=(0.6, -0.2, 0.4, 0.1), activate=True)
        self.ledger.commit_batch_checkpoint(
            "B-V2", "v2.0.0", v2.revision, compute_payload_digest({"v": 2}), 5, 0, 0, (0.61, -0.2, 0.4, 0.1), 0.33
        )
        rb = self.ledger.rollback_policy("v1.0.0")
        self.assertEqual(rb.target_version, "v1.0.0")
        self.assertEqual(rb.frozen_batches, 1)
        self.assertEqual(rb.frozen_checkpoints, 1)
        self.assertEqual(self.ledger.get_active_policy().version_id, "v1.0.0")
        rec = self.ledger.get_batch_record("B-V2")
        self.assertIsNotNone(rec)
        self.assertTrue(rec.frozen)  # type: ignore[union-attr]
        with self.assertRaises(StalePolicyError):
            self.ledger.assert_policy_current("v2.0.0")

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        r1 = self.ledger.commit_batch_checkpoint(
            "B-R1", "v1.0.0", self.p1.revision, compute_payload_digest({"r": 1}), 2, 0, 0, (0.46, -0.34, 0.3, 0.25), 0.4
        )
        self.ledger.commit_batch_checkpoint(
            "B-R2", "v1.0.0", r1.policy_revision, compute_payload_digest({"r": 2}), 2, 0, 1, (0.47, -0.33, 0.3, 0.25), 0.38
        )
        ret = self.ledger.retract_batch("B-R1", reason="delayed_lab_test_failure")
        self.assertGreaterEqual(ret.frozen_checkpoints, 1)
        b1 = self.ledger.get_batch_record("B-R1")
        self.assertIsNotNone(b1)
        self.assertTrue(b1.retracted and b1.frozen)  # type: ignore[union-attr]

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = os.path.join(tmp, "wal_test.db")
            w1 = GasketCkptWalService(db_file)
            p = w1.ensure_default_policy()
            w1.commit_batch_checkpoint(
                "B-DISK", "v1.0.0", p.revision, compute_payload_digest({"d": 1}), 2, 0, 0, (0.5, -0.3, 0.3, 0.2), 0.41
            )
            w1.close()

            w2 = GasketCkptWalService(db_file)
            active = w2.get_active_policy()
            ckpts = w2.list_checkpoints()
            w2.close()
            self.assertEqual(active.revision, p.revision + 1)
            self.assertEqual(len(ckpts), 1)
            self.assertEqual(ckpts[0].batch_id, "B-DISK")


if __name__ == "__main__":
    unittest.main()
