"""Data contracts for micro-batch gradient accumulation and norm-clipped weight updates."""

from __future__ import annotations

from dataclasses import dataclass

from gasket_fit_rank.profile_tree_red.contracts import ShardReductionResult


@dataclass
class AccumState:
    """Mutable micro-batch accumulation buffer bound to one policy version."""

    policy_version: str
    policy_revision: int
    step_index: int
    base_weights: tuple[float, float, float, float]
    reductions: list[ShardReductionResult]
    skipped_padding_slices: int = 0
    total_active_queries: int = 0


@dataclass(frozen=True)
class WeightUpdateStep:
    """Deterministic weight update result produced after finalizing accumulated gradients."""

    policy_version: str
    policy_revision: int
    step_index: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    active_queries: int
    skipped_padding_slices: int
    mean_loss: float
    prev_weights: tuple[float, float, float, float]
    mean_grad: tuple[float, float, float, float]
    new_weights: tuple[float, float, float, float]
    tree_depth: int
