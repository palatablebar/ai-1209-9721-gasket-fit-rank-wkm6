"""Data contracts for ozone/UV aging drift detection and ranking commit gating."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GateThresholds:
    """Engineering thresholds governing EPDM drift quarantine and coastal tail preservation."""

    drift_z_threshold: float = 4.5
    shore_tail_min: float = 78.0
    wind_tail_min_kpa: float = 4.2
    max_compression_set_pct: float = 48.0
    min_uv_margin: float = 12.0
    max_weight_delta_l2: float = 0.85
    max_quarantine_ratio: float = 0.50


@dataclass(frozen=True)
class DriftMetrics:
    """Computed weather-aging and cross-batch shift indicators for a filtered batch."""

    valid_count: int
    quarantined_spikes: int
    preserved_tail_count: int
    quarantine_ratio: float
    weight_delta_l2: float
    mean_compression_set: float
    mean_uv_margin: float
    tail_downweight_factor: float
    native_valid_count: int = 0
    borrowed_valid_count: int = 0
    native_quarantined_spikes: int = 0
    borrowed_quarantined_spikes: int = 0
    native_quarantine_ratio: float = 0.0


@dataclass(frozen=True)
class GateVerdict:
    """Commit gate decision with quarantined profile IDs and preserved tail IDs."""

    allow_commit: bool
    decision: str
    policy_version: str
    policy_revision: int
    metrics: DriftMetrics
    quarantined_profiles: tuple[str, ...] = field(default_factory=tuple)
    preserved_tail_profiles: tuple[str, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)
    borrowed_quarantined_profiles: tuple[str, ...] = field(default_factory=tuple)
