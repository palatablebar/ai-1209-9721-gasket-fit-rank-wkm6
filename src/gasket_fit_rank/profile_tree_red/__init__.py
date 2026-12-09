"""Pairwise binary-tree deterministic reduction across EPDM profile shards and micro-batches."""

from gasket_fit_rank.profile_tree_red.contracts import (
    QueryGradContribution,
    ShardReductionResult,
    TreeReductionSummary,
)
from gasket_fit_rank.profile_tree_red.service import (
    ProfileTreeRedService,
    pairwise_tree_sum_decimal,
    pairwise_tree_sum_float,
)

__all__ = [
    "ProfileTreeRedService",
    "QueryGradContribution",
    "ShardReductionResult",
    "TreeReductionSummary",
    "pairwise_tree_sum_decimal",
    "pairwise_tree_sum_float",
]
