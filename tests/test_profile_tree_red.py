"""Unit tests for profile_tree_red pairwise binary-tree deterministic reduction."""

from __future__ import annotations

import math
import random
import unittest

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)
from gasket_fit_rank.gasket_ckpt_wal import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.profile_tree_red import ProfileTreeRedService, pairwise_tree_sum_float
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


class TestProfileTreeRed(unittest.TestCase):
    """Tests for pairwise binary-tree sum and stabilized listwise softmax gradients."""

    def setUp(self) -> None:
        self.ing = CurtainReqInService()
        self.filt = ShorePadFilterService()
        self.red = ProfileTreeRedService()
        self.win = WindowSpec(1000, 2000, 500)
        self.policy = _policy()

    def test_pairwise_tree_sum_resists_cancellation(self) -> None:
        vals = [1e15] + [0.1] * 20 + [-1e15]
        self.assertAlmostEqual(pairwise_tree_sum_float(vals), 2.0, places=9)

    def test_extreme_logits_remain_finite_without_overflow(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 82.0, 14.0, 5.0, 90.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 48.0, 42.0, 1.2, 25.0, 0.0),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("B-EXT", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        res = self.red.reduce_slice(filt.slices[0], self.policy, weights=(10000.0, -10000.0, 10000.0, 10000.0))
        self.assertTrue(math.isfinite(float(res.loss_sum)))
        self.assertTrue(all(math.isfinite(float(g)) for g in res.grad_sum))

    def test_permutation_and_shard_split_invariance(self) -> None:
        cands = [
            GasketCandidate(f"Q{q}", f"P{p}", 1500, 55.0 + q * 3 + p, 15.0 + p * 2, 2.0 + q * 0.4, 55.0 + p * 4, 1.0 if p == 0 else 0.25)
            for q in range(6)
            for p in range(3)
        ]
        ing_a = self.ing.slice_into_micro_batches(CurtainQueryBatch("BA", "v1.0.0", self.win, tuple(cands)), queries_per_slice=2)
        filt_a = self.filt.normalize_slices(ing_a.slices, self.policy)
        reds_a = [self.red.reduce_slice(sl, self.policy) for sl in filt_a.slices]
        sum_a = self.red.merge_reductions(reds_a, self.policy)

        shuffled = list(cands)
        random.Random(17).shuffle(shuffled)
        ing_b = self.ing.slice_into_micro_batches(CurtainQueryBatch("BB", "v1.0.0", self.win, tuple(shuffled)), queries_per_slice=1)
        filt_b = self.filt.normalize_slices(ing_b.slices, self.policy)
        reds_b = [self.red.reduce_slice(sl, self.policy) for sl in filt_b.slices]
        sum_b = self.red.merge_reductions(list(reversed(reds_b)), self.policy)

        self.assertEqual(sum_a.active_queries, sum_b.active_queries)
        self.assertEqual(sum_a.exact_grad_sum, sum_b.exact_grad_sum)
        self.assertEqual(sum_a.exact_loss_sum, sum_b.exact_loss_sum)

    def test_padding_candidates_contribute_zero_to_softmax_and_grad(self) -> None:
        cands = (
            GasketCandidate("Q1", "P1", 1500, 62.0, 18.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q1", "P2", 1500, 74.0, 24.0, 4.0, 75.0, 0.2),
        )
        ing_np = self.ing.slice_into_micro_batches(CurtainQueryBatch("NP", "v1.0.0", self.win, cands), pad_candidates_per_query=0)
        ing_p = self.ing.slice_into_micro_batches(CurtainQueryBatch("P", "v1.0.0", self.win, cands), pad_candidates_per_query=5)
        f_np = self.filt.normalize_slices(ing_np.slices, self.policy)
        f_p = self.filt.normalize_slices(ing_p.slices, self.policy)
        r_np = self.red.reduce_slice(f_np.slices[0], self.policy)
        r_p = self.red.reduce_slice(f_p.slices[0], self.policy)
        self.assertEqual(r_np.grad_sum, r_p.grad_sum)
        self.assertEqual(r_np.loss_sum, r_p.loss_sum)

    def test_zero_relevance_query_is_inactive(self) -> None:
        cands = (
            GasketCandidate("Q0", "P1", 1500, 60.0, 20.0, 3.0, 60.0, 0.0),
            GasketCandidate("Q0", "P2", 1500, 70.0, 22.0, 3.5, 65.0, 0.0),
        )
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("ZR", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        red = self.red.reduce_slice(filt.slices[0], self.policy)
        self.assertEqual(red.active_queries, 0)
        self.assertEqual(red.grad_sum, ("0", "0", "0", "0"))

    def test_merge_rejects_mismatched_or_frozen_policy(self) -> None:
        cands = (GasketCandidate("Q1", "P1", 1500, 62.0, 18.0, 3.0, 60.0, 1.0),)
        ing = self.ing.slice_into_micro_batches(CurtainQueryBatch("BM-1", "v1.0.0", self.win, cands))
        filt = self.filt.normalize_slices(ing.slices, self.policy)
        red = self.red.reduce_slice(filt.slices[0], self.policy)
        with self.assertRaises(StalePolicyError):
            self.red.merge_reductions([red], _policy(version="v2.0.0"))
        with self.assertRaises(StalePolicyError):
            self.red.merge_reductions([red], _policy(version="v1.0.0", frozen=True))


if __name__ == "__main__":
    unittest.main()
