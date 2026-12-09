"""Unit tests for weather_drift_gate aging spike quarantine and tail preservation."""

from __future__ import annotations

import unittest

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)
from gasket_fit_rank.gasket_ckpt_wal import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.profile_tree_red import ProfileTreeRedService
from gasket_fit_rank.seal_weight_accum import SealWeightAccumService
from gasket_fit_rank.shore_pad_filter import ShorePadFilterService
from gasket_fit_rank.weather_drift_gate import GateThresholds, WeatherDriftGateService


def _policy(version: str = "v1.0.0", frozen: bool = False) -> GasketPolicyRecord:
    return GasketPolicyRecord(
        version_id=version,
        revision=1,
        learning_rate=0.08,
        lr_decay=0.02,
        max_grad_norm=2.5,
        min_scale_floor=1e-6,
        weights=(0.45, -0.35, 0.30, 0.25),
        is_active=True,
        frozen=frozen,
        created_at_ms=1000,
    )


class TestWeatherDriftGate(unittest.TestCase):
    """Tests for ozone/UV aging quarantine vs high-wind coastal tail preservation."""

    def setUp(self) -> None:
        self.ing = CurtainReqInService()
        self.filt = ShorePadFilterService()
        self.red = ProfileTreeRedService()
        self.accum = SealWeightAccumService(self.red)
        self.gate = WeatherDriftGateService(GateThresholds(drift_z_threshold=2.2))
        self.win = WindowSpec(1000, 2000, 500)
        self.policy = _policy()

    def test_aging_spike_quarantined_while_high_wind_tail_preserved(self) -> None:
        cands = [
            GasketCandidate("Q1", "P-NORM1", 1500, 64.0, 20.0, 2.8, 65.0, 0.8),
            GasketCandidate("Q1", "P-NORM2", 1500, 65.0, 21.0, 2.9, 64.0, 0.2),
            GasketCandidate("Q1", "P-TAIL", 1500, 82.0, 24.0, 5.2, 72.0, 1.0),
            GasketCandidate("Q1", "P-AGED", 1500, 66.0, 62.0, 2.9, 8.0, 0.0),
        ]
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BG", "v1.0.0", self.win, tuple(cands)))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        verdict = self.gate.evaluate_gate(filt, step, self.policy)
        self.assertTrue(verdict.allow_commit)
        self.assertEqual(verdict.decision, "commit_with_tail_downweight")
        self.assertEqual(verdict.quarantined_profiles, ("Q1:P-AGED",))
        self.assertEqual(verdict.preserved_tail_profiles, ("Q1:P-TAIL",))
        self.assertAlmostEqual(verdict.metrics.tail_downweight_factor, 0.75)

    def test_excessive_aging_spikes_block_commit(self) -> None:
        cands = (
            GasketCandidate("Q1", "P-BAD1", 1500, 60.0, 75.0, 2.0, 5.0, 1.0),
            GasketCandidate("Q1", "P-BAD2", 1500, 62.0, 68.0, 2.2, 7.0, 0.2),
            GasketCandidate("Q1", "P-GOOD", 1500, 65.0, 19.0, 3.0, 66.0, 0.5),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BB", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        verdict = self.gate.evaluate_gate(filt, step, self.policy)
        self.assertFalse(verdict.allow_commit)
        self.assertEqual(verdict.decision, "quarantine_block")
        self.assertIn("excessive_weather_aging_spikes", verdict.reasons)

    def test_cross_batch_parity_drift_blocks_commit(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 64.0, 20.0, 3.0, 65.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 70.0, 22.0, 3.5, 70.0, 0.2),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BP", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        verdict = self.gate.evaluate_gate(filt, step, self.policy, cross_batch_max_drift=1e-4)
        self.assertFalse(verdict.allow_commit)
        self.assertEqual(verdict.decision, "parity_mismatch_block")

    def test_all_padding_batch_returns_noop_commit(self) -> None:
        pad_sl = self.ing.build_all_padding_slice("BPAD", "v1.0.0", "QP", 4, 2000)
        filt = self.filt.normalize_slices([pad_sl], self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        verdict = self.gate.evaluate_gate(filt, step, self.policy)
        self.assertTrue(verdict.allow_commit)
        self.assertEqual(verdict.decision, "noop_all_padding")

    def test_weight_delta_guardrail_blocks_extreme_step(self) -> None:
        strict_gate = WeatherDriftGateService(GateThresholds(max_weight_delta_l2=0.001))
        cands = (
            GasketCandidate("Q1", "P1", 1500, 60.0, 18.0, 2.5, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 75.0, 25.0, 4.0, 75.0, 0.0),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BGW", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        verdict = strict_gate.evaluate_gate(filt, step, self.policy)
        self.assertFalse(verdict.allow_commit)
        self.assertIn("weight_delta_exceeds_guardrail", verdict.reasons)

    def test_stale_policy_version_raises_at_gate(self) -> None:
        cands = (GasketCandidate("Q1", "P1", 1500, 64.0, 20.0, 3.0, 65.0, 1.0),)
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BST", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], self.policy)], self.policy)
        with self.assertRaises(StalePolicyError):
            self.gate.evaluate_gate(filt, step, _policy(version="v2.0.0"))


if __name__ == "__main__":
    unittest.main()
