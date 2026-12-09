"""Canonical pairwise binary-tree reduction for listwise gasket profile ranking."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, localcontext
import math
from typing import Sequence

from gasket_fit_rank.gasket_ckpt_wal.contracts import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.profile_tree_red.contracts import (
    QueryGradContribution,
    ShardReductionResult,
    TreeReductionSummary,
)
from gasket_fit_rank.shore_pad_filter.contracts import FilteredSlice, NormalizedCandidate

DEC_PREC = 50
LOGIT_SHIFT_FLOOR = -80.0


def pairwise_tree_sum_decimal(values: Sequence[Decimal]) -> tuple[Decimal, int]:
    """Sum Decimal values using a balanced pairwise binary tree, returning (sum, depth)."""
    if not values:
        return Decimal(0), 0
    with localcontext() as ctx:
        ctx.prec = DEC_PREC
        level = list(values)
        depth = 0
        while len(level) > 1:
            next_level: list[Decimal] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    next_level.append(level[idx] + level[idx + 1])
                else:
                    next_level.append(level[idx])
            level = next_level
            depth += 1
        return level[0], depth


def pairwise_tree_sum_float(values: Sequence[float]) -> float:
    """Convenience float wrapper around balanced pairwise binary-tree summation."""
    if not values:
        return 0.0
    decs = [Decimal(repr(float(v))) for v in values]
    total, _ = pairwise_tree_sum_decimal(decs)
    return float(total)


def _pairwise_tree_sum_vectors(
    vectors: Sequence[tuple[Decimal, Decimal, Decimal, Decimal]],
) -> tuple[tuple[Decimal, Decimal, Decimal, Decimal], int]:
    """Reduce 4D Decimal gradient vectors via balanced pairwise binary tree."""
    if not vectors:
        zero = Decimal(0)
        return (zero, zero, zero, zero), 0
    with localcontext() as ctx:
        ctx.prec = DEC_PREC
        level = list(vectors)
        depth = 0
        while len(level) > 1:
            next_level: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
            for idx in range(0, len(level), 2):
                if idx + 1 < len(level):
                    a = level[idx]
                    b = level[idx + 1]
                    next_level.append((a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]))
                else:
                    next_level.append(level[idx])
            level = next_level
            depth += 1
        return level[0], depth


class ProfileTreeRedService:
    """Computes listwise stabilized softmax gradients and merges via binary-tree reduction."""

    def compute_query_contribution(
        self,
        query_id: str,
        candidates: Sequence[NormalizedCandidate],
        weights: tuple[float, float, float, float],
    ) -> QueryGradContribution:
        """Evaluate max-shifted stabilized softmax loss and gradient for one query group."""
        valid = sorted(
            (c for c in candidates if not c.is_padding and c.mask > 0.0),
            key=lambda c: c.profile_id,
        )
        if not valid:
            return QueryGradContribution(
                query_id=query_id,
                grad_vec=("0", "0", "0", "0"),
                loss_value="0",
                valid_candidates=0,
                active=False,
            )

        with localcontext() as ctx:
            ctx.prec = DEC_PREC
            w_dec = [Decimal(repr(float(w))) for w in weights]
            rel_vals = [Decimal(repr(float(c.fit_relevance))) for c in valid]
            rel_total, _ = pairwise_tree_sum_decimal(rel_vals)
            if rel_total <= Decimal(0):
                return QueryGradContribution(
                    query_id=query_id,
                    grad_vec=("0", "0", "0", "0"),
                    loss_value="0",
                    valid_candidates=len(valid),
                    active=False,
                )

            logits: list[Decimal] = []
            for cand in valid:
                s = Decimal(0)
                for dim in range(4):
                    s += w_dec[dim] * Decimal(repr(float(cand.norm_features[dim])))
                logits.append(s)

            peak_logit = max(logits)
            exp_terms: list[Decimal] = []
            shifted_logits: list[Decimal] = []
            for s in logits:
                delta = s - peak_logit
                shifted_logits.append(delta)
                delta_f = float(delta)
                if delta_f < LOGIT_SHIFT_FLOOR:
                    exp_terms.append(Decimal(0))
                else:
                    exp_terms.append(Decimal(repr(math.exp(delta_f))))

            denom, _ = pairwise_tree_sum_decimal(exp_terms)
            if denom <= Decimal(0):
                denom = Decimal(1)
            log_denom = Decimal(repr(math.log(float(denom))))

            loss_terms: list[Decimal] = []
            grad_terms: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
            for idx, cand in enumerate(valid):
                prob_i = exp_terms[idx] / denom
                target_i = rel_vals[idx] / rel_total
                if target_i > Decimal(0):
                    # Stable cross-entropy term: -q_i * ((s_i - m) - log(Z))
                    loss_terms.append(-target_i * (shifted_logits[idx] - log_denom))
                diff_p = prob_i - target_i
                grad_terms.append(
                    (
                        diff_p * Decimal(repr(float(cand.norm_features[0]))),
                        diff_p * Decimal(repr(float(cand.norm_features[1]))),
                        diff_p * Decimal(repr(float(cand.norm_features[2]))),
                        diff_p * Decimal(repr(float(cand.norm_features[3]))),
                    )
                )

            q_loss, _ = pairwise_tree_sum_decimal(loss_terms)
            q_grad, _ = _pairwise_tree_sum_vectors(grad_terms)
            return QueryGradContribution(
                query_id=query_id,
                grad_vec=(str(q_grad[0]), str(q_grad[1]), str(q_grad[2]), str(q_grad[3])),
                loss_value=str(q_loss),
                valid_candidates=len(valid),
                active=True,
            )

    def reduce_slice(
        self,
        sl: FilteredSlice,
        active_policy: GasketPolicyRecord,
        weights: tuple[float, float, float, float] | None = None,
    ) -> ShardReductionResult:
        """Compute canonical pairwise binary-tree reduction for one normalized slice."""
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen")
        if sl.policy_version != active_policy.version_id:
            raise StalePolicyError(
                f"slice policy {sl.policy_version} does not match active {active_policy.version_id}"
            )

        eval_weights = weights if weights is not None else active_policy.weights
        grouped: dict[str, list[NormalizedCandidate]] = defaultdict(list)
        for cand in sl.candidates:
            grouped[cand.query_id].append(cand)

        contributions: list[QueryGradContribution] = []
        active_grads: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
        active_losses: list[Decimal] = []

        with localcontext() as ctx:
            ctx.prec = DEC_PREC
            for q_id in sorted(grouped.keys()):
                contrib = self.compute_query_contribution(q_id, grouped[q_id], eval_weights)
                contributions.append(contrib)
                if contrib.active:
                    active_grads.append(
                        (
                            Decimal(contrib.grad_vec[0]),
                            Decimal(contrib.grad_vec[1]),
                            Decimal(contrib.grad_vec[2]),
                            Decimal(contrib.grad_vec[3]),
                        )
                    )
                    active_losses.append(Decimal(contrib.loss_value))

            grad_sum, _ = _pairwise_tree_sum_vectors(active_grads)
            loss_sum, _ = pairwise_tree_sum_decimal(active_losses)
            return ShardReductionResult(
                source_id=f"{sl.batch_id}#slice-{sl.slice_index}",
                policy_version=active_policy.version_id,
                policy_revision=sl.policy_revision,
                active_queries=len(active_losses),
                grad_sum=(str(grad_sum[0]), str(grad_sum[1]), str(grad_sum[2]), str(grad_sum[3])),
                loss_sum=str(loss_sum),
                query_contributions=tuple(contributions),
            )

    def merge_reductions(
        self,
        reductions: Sequence[ShardReductionResult],
        active_policy: GasketPolicyRecord,
    ) -> TreeReductionSummary:
        """Merge micro-batch or shard reductions deterministically via canonical query order."""
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen")
        if not reductions:
            return TreeReductionSummary(
                policy_version=active_policy.version_id,
                policy_revision=active_policy.revision,
                active_queries=0,
                grad_sum=(0.0, 0.0, 0.0, 0.0),
                mean_loss=0.0,
                tree_depth=0,
                exact_grad_sum=("0", "0", "0", "0"),
                exact_loss_sum="0",
            )

        all_contribs: list[QueryGradContribution] = []
        for red in reductions:
            if red.policy_version != active_policy.version_id:
                raise StalePolicyError(
                    f"reduction policy {red.policy_version} does not match active {active_policy.version_id}"
                )
            all_contribs.extend(c for c in red.query_contributions if c.active)

        all_contribs.sort(key=lambda c: c.query_id)
        with localcontext() as ctx:
            ctx.prec = DEC_PREC
            vecs = [
                (
                    Decimal(c.grad_vec[0]),
                    Decimal(c.grad_vec[1]),
                    Decimal(c.grad_vec[2]),
                    Decimal(c.grad_vec[3]),
                )
                for c in all_contribs
            ]
            losses = [Decimal(c.loss_value) for c in all_contribs]
            grad_sum, depth = _pairwise_tree_sum_vectors(vecs)
            loss_sum, _ = pairwise_tree_sum_decimal(losses)
            n_q = len(all_contribs)
            mean_loss = float(loss_sum / Decimal(n_q)) if n_q > 0 else 0.0
            return TreeReductionSummary(
                policy_version=active_policy.version_id,
                policy_revision=active_policy.revision,
                active_queries=n_q,
                grad_sum=(float(grad_sum[0]), float(grad_sum[1]), float(grad_sum[2]), float(grad_sum[3])),
                mean_loss=mean_loss,
                tree_depth=depth,
                exact_grad_sum=(str(grad_sum[0]), str(grad_sum[1]), str(grad_sum[2]), str(grad_sum[3])),
                exact_loss_sum=str(loss_sum),
            )
