"""Unit tests for curtain_req_in ingestion, window gating, and micro-batch slicing."""

from __future__ import annotations

import unittest

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)


class TestCurtainReqIn(unittest.TestCase):
    """Tests for EPDM gasket batch ingestion and time-window boundaries."""

    def setUp(self) -> None:
        self.svc = CurtainReqInService(default_late_grace_ms=10_000)
        self.win = WindowSpec(window_start_ms=1_000_000, window_end_ms=1_060_000, late_grace_ms=10_000)

    def test_future_window_leak_is_rejected(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_060_001, 65.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1_059_999, 68.0, 22.0, 3.1, 62.0, 0.5),
        )
        res = self.svc.slice_into_micro_batches(CurtainQueryBatch("B1", "v1.0.0", self.win, cands))
        self.assertEqual(res.accepted_count, 1)
        self.assertEqual(len(res.rejected), 1)
        self.assertEqual(res.rejected[0].reason, "future_window_leak")

    def test_late_grace_accepted_and_expired_rejected(self) -> None:
        cands = (
            GasketCandidate("Q1", "P-GRACE", 990_000, 62.0, 18.0, 2.8, 55.0, 1.0),
            GasketCandidate("Q1", "P-EXPIRED", 989_999, 62.0, 18.0, 2.8, 55.0, 0.2),
        )
        res = self.svc.slice_into_micro_batches(CurtainQueryBatch("B2", "v1.0.0", self.win, cands))
        self.assertEqual(res.accepted_count, 1)
        self.assertEqual(len(res.rejected), 1)
        self.assertEqual(res.rejected[0].reason, "expired_late_arrival")
        self.assertEqual(res.slices[0].candidates[0].profile_id, "P-GRACE")

    def test_padding_slots_added_deterministically(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1_010_000, 65.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q2", "P2", 1_020_000, 70.0, 21.0, 3.4, 64.0, 0.8),
        )
        res = self.svc.slice_into_micro_batches(
            CurtainQueryBatch("B3", "v1.0.0", self.win, cands),
            queries_per_slice=1,
            pad_candidates_per_query=4,
        )
        self.assertEqual(len(res.slices), 2)
        self.assertEqual(res.padding_added, 6)
        self.assertEqual(res.slices[0].valid_count, 1)
        self.assertEqual(res.slices[0].padding_count, 3)

    def test_all_padding_slice_construction(self) -> None:
        sl = self.svc.build_all_padding_slice("B-PAD", "v1.0.0", "Q-EMPTY", 5, 1_060_000)
        self.assertEqual(sl.valid_count, 0)
        self.assertEqual(sl.padding_count, 5)
        self.assertTrue(all(c.is_padding for c in sl.candidates))

    def test_parse_raw_batch_and_validation_errors(self) -> None:
        raw = {
            "batch_id": "RAW-01",
            "policy_version": "v1.0.0",
            "window": {"window_start_ms": 100, "window_end_ms": 200, "late_grace_ms": 20},
            "candidates": [
                {
                    "query_id": "Q1",
                    "profile_id": "EPDM-01",
                    "event_ts_ms": 150,
                    "shore_hardness": 64.0,
                    "compression_set_pct": 19.0,
                    "wind_load_kpa": 3.2,
                    "uv_aging_margin": 72.0,
                    "fit_relevance": 1.0,
                }
            ],
        }
        batch = self.svc.parse_raw_batch(raw)
        self.assertEqual(batch.batch_id, "RAW-01")
        self.assertEqual(len(batch.candidates), 1)
        with self.assertRaises(ValueError):
            self.svc.parse_raw_batch({"policy_version": "v1.0.0", "candidates": []})

    def test_merge_shards_rejects_mismatched_policy_version(self) -> None:
        b1 = CurtainQueryBatch("S1", "v1.0.0", self.win, (GasketCandidate("Q1", "P1", 1_010_000, 65.0, 20.0, 3.0, 60.0, 1.0),))
        b2 = CurtainQueryBatch("S2", "v2.0.0", self.win, (GasketCandidate("Q2", "P2", 1_010_000, 66.0, 20.0, 3.0, 60.0, 1.0),))
        merged = self.svc.merge_shards([b1], "MERGED-1")
        self.assertEqual(len(merged.candidates), 1)
        with self.assertRaises(ValueError):
            self.svc.merge_shards([b1, b2], "M-BAD")


if __name__ == "__main__":
    unittest.main()
