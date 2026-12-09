"""Data contracts for Shore hardness normalization, padding zero-mask, and sentinel filtering."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChannelStats:
    """Mean and standard deviation per feature channel with zero-variance floor."""

    means: tuple[float, float, float, float]
    stds: tuple[float, float, float, float]
    valid_count: int
    min_scale_floor: float
    constant_channels: tuple[bool, bool, bool, bool] = (False, False, False, False)


@dataclass(frozen=True)
class ShardMomentSummary:
    """Anchor-shifted exact decimal moment summary for cross-shard merging."""

    shard_id: str
    valid_count: int
    anchors: tuple[str, str, str, str]
    shifted_sums: tuple[str, str, str, str]
    shifted_sq_sums: tuple[str, str, str, str]


@dataclass(frozen=True)
class SentinelIsolation:
    """Audit record for a candidate isolated due to sentinel or non-finite values."""

    query_id: str
    profile_id: str
    reason: str
    raw_features: tuple[float, float, float, float]


@dataclass(frozen=True)
class NormalizedCandidate:
    """Normalized EPDM gasket candidate with explicit padding mask (1.0 valid, 0.0 pad)."""

    query_id: str
    profile_id: str
    shard_id: str
    raw_features: tuple[float, float, float, float]
    norm_features: tuple[float, float, float, float]
    fit_relevance: float
    mask: float
    is_padding: bool
    slot_id: str = ""
    origin_slot_id: str = ""
    is_borrowed: bool = False


@dataclass(frozen=True)
class FilteredSlice:
    """Normalized micro-batch slice bound to a verified policy version."""

    batch_id: str
    slice_index: int
    policy_version: str
    policy_revision: int
    candidates: tuple[NormalizedCandidate, ...]
    valid_count: int
    padding_count: int


@dataclass(frozen=True)
class FilteredBatch:
    """Output of filtering and normalizing all micro-batch slices."""

    batch_id: str
    policy_version: str
    policy_revision: int
    stats: ChannelStats
    slices: tuple[FilteredSlice, ...]
    isolated: tuple[SentinelIsolation, ...] = field(default_factory=tuple)
    valid_candidates: int = 0
    padding_candidates: int = 0
