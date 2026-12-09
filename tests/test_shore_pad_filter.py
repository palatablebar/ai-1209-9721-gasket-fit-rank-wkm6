"""Unit tests for shore_pad_filter normalization, sentinel isolation, and zero-masking."""

from __future__ import annotations

import unittest

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)
from gasket_fit_rank.gasket_ckpt_wal import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.shore_pad_filter import ShorePadFilterService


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


class TestShorePadFilter(unittest.TestCase):
    """Tests for shifted moments, sentinel isolation, padding masks, and policy guard."""

    def setUp(self) -> None:
        self.ing = CurtainReqInService()
        self.filt = ShorePadFilterService()
        self.win = WindowSpec(1000, 2000, 500)
        self.policy = _policy()

    def test_large_offset_moments_resist_cancellation(self) -> None:
        offset = 1e9
        cands = (
            GasketCandidate("Q1", "P1", 1500, offset + 1.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, offset + 3.0, 20.0, 3.0, 60.0, 0.2),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-OFF", "v1.0.0", self.win, cands))
        res = self.filt.normalize_slices(ing.slices, self.policy)
        self.assertAlmostEqual(res.stats.means[0], offset + 2.0, places=6)
        self.assertAlmostEqual(res.stats.stds[0], 1.0, places=6)
        self.assertAlmostEqual(res.slices[0].candidates[0].norm_features[0], -1.0, places=6)
        self.assertAlmostEqual(res.slices[0].candidates[1].norm_features[0], 1.0, places=6)

    def test_zero_variance_channel_uses_min_scale_floor(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 70.0, 25.0, 3.5, 65.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 70.0, 25.0, 3.5, 65.0, 0.4),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-ZV", "v1.0.0", self.win, cands))
        res = self.filt.normalize_slices(ing.slices, self.policy)
        for std in res.stats.stds:
            self.assertEqual(std, self.policy.min_scale_floor)
        for c in res.slices[0].candidates:
            self.assertEqual(c.norm_features, (0.0, 0.0, 0.0, 0.0))

    def test_sentinels_and_non_finite_are_isolated(self) -> None:
        cands = (
            GasketCandidate("Q1", "P-OK1", 1500, 60.0, 18.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P-OK2", 1500, 80.0, 22.0, 4.0, 80.0, 0.4),
            GasketCandidate("Q1", "P-SENT", 1500, -9999.0, 20.0, 3.0, 60.0, 0.5),
            GasketCandidate("Q1", "P-NAN", 1500, 65.0, float("nan"), 3.0, 60.0, 0.5),
            GasketCandidate("Q1", "P-INF", 1500, 65.0, 20.0, float("inf"), 60.0, 0.5),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-SEN", "v1.0.0", self.win, cands))
        res = self.filt.normalize_slices(ing.slices, self.policy)
        self.assertEqual(res.valid_candidates, 2)
        self.assertEqual(len(res.isolated), 3)
        self.assertAlmostEqual(res.stats.means[0], 70.0, places=6)

    def test_padding_slots_receive_zero_mask_and_do_not_shift_stats(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 60.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 80.0, 30.0, 5.0, 80.0, 0.2),
        )
        ing_no_pad = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-NP", "v1.0.0", self.win, cands), pad_candidates_per_query=0)
        ing_pad = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-P", "v1.0.0", self.win, cands), pad_candidates_per_query=6)
        res_np = self.filt.normalize_slices(ing_no_pad.slices, self.policy)
        res_p = self.filt.normalize_slices(ing_pad.slices, self.policy)
        self.assertEqual(res_np.stats.means, res_p.stats.means)
        self.assertEqual(res_np.stats.stds, res_p.stats.stds)
        pad_cands = [c for c in res_p.slices[0].candidates if c.is_padding]
        self.assertEqual(len(pad_cands), 4)
        self.assertTrue(all(c.mask == 0.0 and c.norm_features == (0.0, 0.0, 0.0, 0.0) for c in pad_cands))

    def test_shard_moment_merge_matches_unsharded_stats(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 58.0, 16.0, 2.5, 52.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 64.0, 20.0, 3.2, 68.0, 0.3),
            GasketCandidate("Q2", "P3", 1500, 72.0, 24.0, 3.8, 74.0, 1.0),
            GasketCandidate("Q2", "P4", 1500, 78.0, 28.0, 4.5, 86.0, 0.1),
        )
        full_sum = self.filt.summarize_shard_moments(cands, "full")
        s1 = self.filt.summarize_shard_moments(cands[:2], "s1")
        s2 = self.filt.summarize_shard_moments(cands[2:], "s2")
        stats_full = self.filt.merge_channel_stats([full_sum], 1e-6)
        stats_merged = self.filt.merge_channel_stats([s1, s2], 1e-6)
        for i in range(4):
            self.assertAlmostEqual(stats_full.means[i], stats_merged.means[i], places=11)
            self.assertAlmostEqual(stats_full.stds[i], stats_merged.stds[i], places=11)

    def test_stale_or_frozen_policy_raises_error(self) -> None:
        cands = (GasketCandidate("Q1", "P1", 1500, 65.0, 20.0, 3.0, 60.0, 1.0),)
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-ST", "v1.0.0", self.win, cands))
        with self.assertRaises(StalePolicyError):
            self.filt.normalize_slices(ing.slices, _policy(version="v2.0.0"))
        with self.assertRaises(StalePolicyError):
            self.filt.normalize_slices(ing.slices, _policy(version="v1.0.0", frozen=True))


if __name__ == "__main__":
    unittest.main()
