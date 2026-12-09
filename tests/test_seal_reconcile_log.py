"""Unit tests for seal_reconcile_log end-to-end orchestration and conservation audit."""

from __future__ import annotations

import unittest

from gasket_fit_rank.curtain_req_in import CurtainQueryBatch, GasketCandidate, WindowSpec
from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService, StalePolicyError
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService


class TestSealReconcileLog(unittest.TestCase):
    """Tests for cross-module orchestration, conservation check, and rollback isolation."""

    def setUp(self) -> None:
        self.svc = SealReconcileLogService(GasketCkptWalService(":memory:"))
        self.win = WindowSpec(1_000_000, 1_060_000, 10_000)

    def tearDown(self) -> None:
        self.svc.close()

    def test_end_to_end_batch_commit_and_conservation_holds(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_020_000, 62.0, 18.0, 3.0, 68.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 74.0, 22.0, 3.8, 72.0, 0.2),
            GasketCandidate("Q1", "P-FUT", 1_080_000, 70.0, 20.0, 3.2, 65.0, 0.5),
            GasketCandidate("Q1", "P-SENT", 1_025_000, -9999.0, 20.0, 3.2, 65.0, 0.5),
        )
        rep = self.svc.process_batch(CurtainQueryBatch("B-E2E", "v1.0.0", self.win, cands), queries_per_slice=2)
        self.assertEqual(rep.status, "committed")
        self.assertTrue(rep.conservation.conserved)
        self.assertEqual(rep.conservation.total_received, 4)
        self.assertEqual(rep.conservation.window_rejected, 1)
        self.assertEqual(rep.conservation.sentinel_isolated, 1)
        self.assertEqual(rep.conservation.valid_after_filter, 2)

    def test_idempotent_batch_reprocess_returns_deduplicated(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_020_000, 64.0, 19.0, 3.1, 66.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 72.0, 23.0, 3.6, 70.0, 0.3),
        )
        batch = CurtainQueryBatch("B-DUP", "v1.0.0", self.win, cands)
        r1 = self.svc.process_batch(batch)
        r2 = self.svc.process_batch(batch)
        self.assertEqual(r1.status, "committed")
        self.assertTrue(r2.deduplicated)
        self.assertEqual(r1.new_weights, r2.new_weights)

    def test_rollback_isolates_v2_and_blocks_stale_v2_batches(self) -> None:
        self.svc.ledger.register_policy("v2.0.0", weights=(0.55, -0.25, 0.35, 0.20), activate=True)
        cands_v2 = (
            GasketCandidate("Q1", "P1", 1_020_000, 62.0, 18.0, 3.0, 65.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 72.0, 22.0, 3.6, 70.0, 0.2),
        )
        self.svc.process_batch(CurtainQueryBatch("B-V2-1", "v2.0.0", self.win, cands_v2))
        rb = self.svc.rollback_policy("v1.0.0")
        self.assertEqual(rb.frozen_checkpoints, 1)

        with self.assertRaises(StalePolicyError):
            self.svc.process_batch(CurtainQueryBatch("B-V2-STALE", "v2.0.0", self.win, cands_v2))

    def test_retract_batch_records_audit_and_freezes_checkpoint(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_020_000, 64.0, 19.0, 3.1, 66.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 72.0, 23.0, 3.6, 70.0, 0.3),
        )
        self.svc.process_batch(CurtainQueryBatch("B-RET", "v1.0.0", self.win, cands))
        rec = self.svc.retract_batch("B-RET", reason="ozone_batch_contaminated")
        self.assertGreaterEqual(rec.frozen_checkpoints, 1)
        summary = self.svc.get_audit_summary()
        self.assertGreaterEqual(summary.frozen_checkpoints, 1)
        self.assertTrue(any(e["status"] == "retracted" for e in summary.entries))

    def test_excessive_aging_spikes_quarantined_without_checkpoint_commit(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_020_000, 60.0, 72.0, 2.5, 6.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 64.0, 66.0, 2.8, 7.0, 0.4),
            GasketCandidate("Q1", "P3", 1_020_000, 68.0, 20.0, 3.2, 70.0, 0.2),
        )
        rep = self.svc.process_batch(CurtainQueryBatch("B-QUAR", "v1.0.0", self.win, cands))
        self.assertEqual(rep.gate_decision, "quarantine_block")
        self.assertEqual(rep.checkpoint_id, "")
        self.assertEqual(self.svc.get_state_snapshot()["total_checkpoints"], 0)

    def test_state_snapshot_and_audit_journal_populated(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_020_000, 63.0, 18.0, 3.0, 68.0, 1.0),
            GasketCandidate("Q1", "P2", 1_020_000, 71.0, 21.0, 3.5, 72.0, 0.2),
        )
        self.svc.process_batch(CurtainQueryBatch("B-ST", "v1.0.0", self.win, cands))
        state = self.svc.get_state_snapshot()
        audit = self.svc.get_audit_summary()
        self.assertEqual(state["total_checkpoints"], 1)
        self.assertEqual(audit.total_checkpoints, 1)
        self.assertGreaterEqual(len(audit.entries), 1)


if __name__ == "__main__":
    unittest.main()
