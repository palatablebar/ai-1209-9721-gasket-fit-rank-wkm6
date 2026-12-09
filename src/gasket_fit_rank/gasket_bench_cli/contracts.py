"""Data contracts for 5-way equivalence verification, fault replay, and linear bench."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ParityModeResult:
    """Result for one execution mode in 5-way equivalence testing."""

    mode: str
    active_queries: int
    mean_loss: float
    weights: tuple[float, float, float, float]


@dataclass(frozen=True)
class ParityReport:
    """Comparison across single-item, micro-batch, full-batch, shuffled, and shard-split runs."""

    all_matched: bool
    max_weight_diff: float
    max_loss_diff: float
    modes: tuple[ParityModeResult, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FaultCaseResult:
    """Outcome of a single fault-replay adversarial scenario."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated report across all adversarial numerical and state fault scenarios."""

    total_cases: int
    passed_cases: int
    all_passed: bool
    cases: tuple[FaultCaseResult, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, latency, and tracemalloc memory baseline for linear scaling verification."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_slice_ms: float
    peak_memory_kib: float
    mean_loss: float

    def to_dict(self) -> dict:
        """Return JSON-serializable benchmark telemetry."""
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_slice_ms": round(self.p95_slice_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "mean_loss": round(self.mean_loss, 12),
        }
