"""Unit tests for seal_weight_accum gradient accumulation, clipping, and decay."""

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


def _policy(
    version: str = "v1.0.0",
    lr: float = 0.1,
    decay: float = 0.05,
    max_norm: float = 2.5,
    frozen: bool = False,
) -> GasketPolicyRecord:
    return GasketPolicyRecord(
        version_id=version,
        revision=1,
        learning_rate=lr,
        lr_decay=decay,
        max_grad_norm=max_norm,
        min_scale_floor=1e-6,
        weights=(0.45, -0.35, 0.30, 0.25),
        is_active=True,
        frozen=frozen,
        created_at_ms=1000,
    )


class TestSealWeightAccum(unittest.TestCase):
    """Tests for micro-batch equivalence, all-padding skips, clipping, and decay."""

    def setUp(self) -> None:
        self.ing = CurtainReqInService()
        self.filt = ShorePadFilterService()
        self.red = ProfileTreeRedService()
        self.accum = SealWeightAccumService(self.red)
        self.win = WindowSpec(1000, 2000, 500)

    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        policy = _policy()
        cands = tuple(
            GasketCandidate(f"Q{q}", f"P{p}", 1500, 58.0 + q * 2 + p, 15.0 + p * 3, 2.2 + q * 0.3, 55.0 + p * 5, 1.0 if p == 0 else 0.2)
            for q in range(8)
            for p in range(3)
        )
        ing_micro = self.ing.slice_into_micro_batches(CurtainQueryBatch("BM", "v1.0.0", self.win, cands), queries_per_slice=2)
        ing_full = self.ing.slice_into_micro_batches(CurtainQueryBatch("BF", "v1.0.0", self.win, cands), queries_per_slice=8)
        f_micro = self.filt.normalize_slices(ing_micro.slices, policy)
        f_full = self.filt.normalize_slices(ing_full.slices, policy)
        step_micro = self.accum.apply_batch_reductions([self.red.reduce_slice(s, policy) for s in f_micro.slices], policy, step_index=0)
        step_full = self.accum.apply_batch_reductions([self.red.reduce_slice(s, policy) for s in f_full.slices], policy, step_index=0)
        self.assertEqual(step_micro.new_weights, step_full.new_weights)
        self.assertAlmostEqual(step_micro.mean_loss, step_full.mean_loss, places=12)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        policy = _policy()
        pad_slice = self.ing.build_all_padding_slice("BP", "v1.0.0", "QP", 4, 2000)
        filt = self.filt.normalize_slices([pad_slice], policy)
        red = self.red.reduce_slice(filt.slices[0], policy)
        step = self.accum.apply_batch_reductions([red], policy, step_index=0)
        self.assertEqual(step.active_queries, 0)
        self.assertEqual(step.skipped_padding_slices, 1)
        self.assertEqual(step.new_weights, policy.weights)
        self.assertEqual(step.mean_grad, (0.0, 0.0, 0.0, 0.0))

    def test_norm_clipping_caps_gradient_norm(self) -> None:
        policy = _policy(max_norm=0.05)
        cands = (
            GasketCandidate("Q1", "P1", 1500, 50.0, 35.0, 1.5, 40.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 82.0, 14.0, 4.8, 88.0, 0.0),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BC", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, policy)
        step = self.accum.apply_batch_reductions([self.red.reduce_slice(filt.slices[0], policy)], policy)
        self.assertTrue(step.was_clipped)
        self.assertLessEqual(step.clipped_grad_norm, 0.05 + 1e-9)

    def test_versioned_learning_rate_decay_schedule(self) -> None:
        policy = _policy(lr=0.1, decay=0.25)
        cands = (
            GasketCandidate("Q1", "P1", 1500, 60.0, 18.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 72.0, 25.0, 4.0, 75.0, 0.1),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BD", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, policy)
        reds = [self.red.reduce_slice(filt.slices[0], policy)]
        s0 = self.accum.apply_batch_reductions(reds, policy, step_index=0)
        s4 = self.accum.apply_batch_reductions(reds, policy, step_index=4)
        self.assertAlmostEqual(s0.effective_lr, 0.1, places=12)
        self.assertAlmostEqual(s4.effective_lr, 0.05, places=12)

    def test_mixed_valid_and_padding_slices_skip_only_empty_slices(self) -> None:
        policy = _policy()
        cands = (
            GasketCandidate("Q1", "P1", 1500, 62.0, 18.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 70.0, 22.0, 3.6, 68.0, 0.2),
        )
        valid_ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BV", "v1.0.0", self.win, cands))
        pad_sl = self.ing.build_all_padding_slice("BV", "v1.0.0", "QP", 3, 2000)
        filt = self.filt.normalize_slices([valid_ing.slices[0], pad_sl], policy)
        reds = [self.red.reduce_slice(sl, policy) for sl in filt.slices]
        step = self.accum.apply_batch_reductions(reds, policy)
        self.assertEqual(step.active_queries, 1)
        self.assertEqual(step.skipped_padding_slices, 1)

    def test_stale_policy_rejected_during_accumulation(self) -> None:
        p1 = _policy(version="v1.0.0")
        p2 = _policy(version="v2.0.0")
        state = self.accum.start_window(p1, step_index=0)
        with self.assertRaises(StalePolicyError):
            self.accum.finalize_step(state, p2)
        with self.assertRaises(StalePolicyError):
            self.accum.start_window(_policy(version="v1.0.0", frozen=True))


if __name__ == "__main__":
    unittest.main()
