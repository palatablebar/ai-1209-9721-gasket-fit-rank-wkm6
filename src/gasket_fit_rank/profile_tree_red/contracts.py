"""Data contracts for pairwise binary-tree deterministic ranking reduction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueryGradContribution:
    """Per-query stabilized softmax ranking loss and gradient vector in exact decimal text."""

    query_id: str
    grad_vec: tuple[str, str, str, str]
    loss_value: str
    valid_candidates: int
    active: bool


@dataclass(frozen=True)
class ShardReductionResult:
    """Reduced gradient and loss summary for one micro-batch slice or shard."""

    source_id: str
    policy_version: str
    policy_revision: int
    active_queries: int
    grad_sum: tuple[str, str, str, str]
    loss_sum: str
    query_contributions: tuple[QueryGradContribution, ...]


@dataclass(frozen=True)
class TreeReductionSummary:
    """Final merged deterministic gradient and mean loss across all slices or shards."""

    policy_version: str
    policy_revision: int
    active_queries: int
    grad_sum: tuple[float, float, float, float]
    mean_loss: float
    tree_depth: int
    exact_grad_sum: tuple[str, str, str, str]
    exact_loss_sum: str
