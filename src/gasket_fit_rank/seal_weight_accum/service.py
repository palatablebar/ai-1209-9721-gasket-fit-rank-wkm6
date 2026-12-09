"""Deterministic micro-batch gradient accumulation, L2 norm clipping, and decayed step."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from gasket_fit_rank.gasket_ckpt_wal.contracts import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.profile_tree_red.contracts import ShardReductionResult
from gasket_fit_rank.profile_tree_red.service import ProfileTreeRedService
from gasket_fit_rank.seal_weight_accum.contracts import AccumState, WeightUpdateStep

DEC_PREC = 50


class SealWeightAccumService:
    """Coordinates micro-batch gradient accumulation and versioned ranking weight updates."""

    def __init__(self, tree_reducer: ProfileTreeRedService | None = None) -> None:
        self._reducer = tree_reducer or ProfileTreeRedService()

    def start_window(self, active_policy: GasketPolicyRecord, step_index: int = 0) -> AccumState:
        """Initialize an accumulation window bound to an unfrozen active policy."""
        if active_policy.frozen:
            raise StalePolicyError(f"cannot start accumulation on frozen policy {active_policy.version_id}")
        if step_index < 0:
            raise ValueError("step_index must be >= 0")
        return AccumState(
            policy_version=active_policy.version_id,
            policy_revision=active_policy.revision,
            step_index=step_index,
            base_weights=active_policy.weights,
            reductions=[],
            skipped_padding_slices=0,
            total_active_queries=0,
        )

    def push_reduction(
        self,
        state: AccumState,
        reduction: ShardReductionResult,
        active_policy: GasketPolicyRecord,
    ) -> bool:
        """Accept a slice/shard reduction if policy matches; skip all-padding slices cleanly."""
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen")
        if active_policy.version_id != state.policy_version:
            raise StalePolicyError(
                f"accumulation buffer bound to {state.policy_version}, active is {active_policy.version_id}"
            )
        if reduction.policy_version != state.policy_version:
            raise StalePolicyError(
                f"reduction version {reduction.policy_version} does not match buffer {state.policy_version}"
            )
        if reduction.active_queries == 0:
            state.skipped_padding_slices += 1
            return False
        state.reductions.append(reduction)
        state.total_active_queries += reduction.active_queries
        return True

    def finalize_step(
        self,
        state: AccumState,
        active_policy: GasketPolicyRecord,
    ) -> WeightUpdateStep:
        """Normalize accumulated gradients across valid queries, clip norm, and update weights."""
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen")
        if active_policy.version_id != state.policy_version:
            raise StalePolicyError(
                f"stale accumulation state {state.policy_version}; active policy is {active_policy.version_id}"
            )

        effective_lr = active_policy.learning_rate / (1.0 + active_policy.lr_decay * state.step_index)
        if not state.reductions or state.total_active_queries == 0:
            return WeightUpdateStep(
                policy_version=active_policy.version_id,
                policy_revision=active_policy.revision,
                step_index=state.step_index,
                effective_lr=effective_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                active_queries=0,
                skipped_padding_slices=state.skipped_padding_slices,
                mean_loss=0.0,
                prev_weights=state.base_weights,
                mean_grad=(0.0, 0.0, 0.0, 0.0),
                new_weights=state.base_weights,
                tree_depth=0,
            )

        summary = self._reducer.merge_reductions(state.reductions, active_policy)
        with localcontext() as ctx:
            ctx.prec = DEC_PREC
            q_count = Decimal(summary.active_queries)
            mean_g_dec = [Decimal(g) / q_count for g in summary.exact_grad_sum]
            norm_sq = sum((g * g for g in mean_g_dec), Decimal(0))
            raw_norm = float(norm_sq.sqrt())
            max_norm = active_policy.max_grad_norm
            was_clipped = False
            scale = Decimal(1)
            if max_norm > 0.0 and raw_norm > max_norm:
                was_clipped = True
                scale = Decimal(repr(max_norm)) / Decimal(repr(raw_norm))

            clipped_g_dec = [g * scale for g in mean_g_dec]
            clipped_norm = math.sqrt(sum(float(g) ** 2 for g in clipped_g_dec))
            lr_dec = Decimal(repr(effective_lr))
            new_w = tuple(
                float(Decimal(repr(state.base_weights[idx])) - lr_dec * clipped_g_dec[idx])
                for idx in range(4)
            )

        return WeightUpdateStep(
            policy_version=active_policy.version_id,
            policy_revision=active_policy.revision,
            step_index=state.step_index,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            active_queries=summary.active_queries,
            skipped_padding_slices=state.skipped_padding_slices,
            mean_loss=summary.mean_loss,
            prev_weights=state.base_weights,
            mean_grad=(
                float(clipped_g_dec[0]),
                float(clipped_g_dec[1]),
                float(clipped_g_dec[2]),
                float(clipped_g_dec[3]),
            ),
            new_weights=(new_w[0], new_w[1], new_w[2], new_w[3]),
            tree_depth=summary.tree_depth,
        )

    def apply_batch_reductions(
        self,
        reductions: Sequence[ShardReductionResult],
        active_policy: GasketPolicyRecord,
        step_index: int = 0,
    ) -> WeightUpdateStep:
        """Convenience single-call accumulation and step finalization."""
        state = self.start_window(active_policy, step_index=step_index)
        for red in reductions:
            self.push_reduction(state, red, active_policy)
        return self.finalize_step(state, active_policy)
