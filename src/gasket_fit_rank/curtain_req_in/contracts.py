"""Data contracts for curtain-wall EPDM gasket profile batch ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GasketCandidate:
    """Single EPDM gasket profile candidate for a curtain-wall wind-load query."""

    query_id: str
    profile_id: str
    event_ts_ms: int
    shore_hardness: float
    compression_set_pct: float
    wind_load_kpa: float
    uv_aging_margin: float
    fit_relevance: float
    shard_id: str = "shard-0"
    is_padding: bool = False
    slot_id: str = ""
    origin_slot_id: str = ""
    is_borrowed: bool = False

    def feature_tuple(self) -> tuple[float, float, float, float]:
        """Return raw four-dimensional gasket feature tuple."""
        return (
            float(self.shore_hardness),
            float(self.compression_set_pct),
            float(self.wind_load_kpa),
            float(self.uv_aging_margin),
        )


@dataclass(frozen=True)
class WindowSpec:
    """Time-window bounds and late arrival grace period in milliseconds."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 15000

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise ValueError("late_grace_ms must be >= 0")


@dataclass(frozen=True)
class CurtainQueryBatch:
    """Inbound batch of EPDM gasket selection candidates under a policy version."""

    batch_id: str
    policy_version: str
    window: WindowSpec
    candidates: tuple[GasketCandidate, ...]
    shard_id: str = "shard-0"


@dataclass(frozen=True)
class WindowRejection:
    """Record describing why a candidate failed time-window admission."""

    query_id: str
    profile_id: str
    event_ts_ms: int
    reason: str


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed-capacity micro-batch slice containing real and optional padding slots."""

    batch_id: str
    slice_index: int
    policy_version: str
    shard_id: str
    candidates: tuple[GasketCandidate, ...]
    valid_count: int
    padding_count: int
    query_ids: tuple[str, ...]


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting and slicing a curtain-wall gasket query batch."""

    batch_id: str
    policy_version: str
    total_received: int
    accepted_count: int
    padding_added: int
    rejected: tuple[WindowRejection, ...] = field(default_factory=tuple)
    slices: tuple[MicroBatchSlice, ...] = field(default_factory=tuple)
