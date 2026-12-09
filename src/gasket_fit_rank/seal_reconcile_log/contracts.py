"""Data contracts for batch reconciliation summaries and pipeline execution reports."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ConservationCheck:
    """Count conservation verification across ingestion, sentinel filter, and drift gate."""

    total_received: int
    window_rejected: int
    padding_received: int
    sentinel_isolated: int
    valid_after_filter: int
    quarantined_spikes: int
    preserved_tail: int
    conserved: bool


@dataclass(frozen=True)
class PipelineRunReport:
    """Complete execution outcome for one curtain-wall EPDM gasket ranking batch."""

    batch_id: str
    status: str
    deduplicated: bool
    policy_version: str
    policy_revision: int
    checkpoint_id: str
    active_queries: int
    skipped_padding_slices: int
    mean_loss: float
    prev_weights: tuple[float, float, float, float]
    new_weights: tuple[float, float, float, float]
    gate_decision: str
    conservation: ConservationCheck
    reasons: tuple[str, ...] = field(default_factory=tuple)
    share_group_id: str = ""
    target_slot_id: str = ""
    borrowed_count: int = 0
    constant_channels: tuple[bool, bool, bool, bool] = (False, False, False, False)

    def to_dict(self) -> dict:
        """Convert report to a JSON-serializable dictionary."""
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "deduplicated": self.deduplicated,
            "policy_version": self.policy_version,
            "policy_revision": self.policy_revision,
            "checkpoint_id": self.checkpoint_id,
            "active_queries": self.active_queries,
            "skipped_padding_slices": self.skipped_padding_slices,
            "mean_loss": round(self.mean_loss, 12),
            "prev_weights": [round(x, 12) for x in self.prev_weights],
            "new_weights": [round(x, 12) for x in self.new_weights],
            "gate_decision": self.gate_decision,
            "reasons": list(self.reasons),
            "share_group_id": self.share_group_id,
            "target_slot_id": self.target_slot_id,
            "borrowed_count": self.borrowed_count,
            "constant_channels": list(self.constant_channels),
            "conservation": {
                "total_received": self.conservation.total_received,
                "window_rejected": self.conservation.window_rejected,
                "padding_received": self.conservation.padding_received,
                "sentinel_isolated": self.conservation.sentinel_isolated,
                "valid_after_filter": self.conservation.valid_after_filter,
                "quarantined_spikes": self.conservation.quarantined_spikes,
                "preserved_tail": self.conservation.preserved_tail,
                "conserved": self.conservation.conserved,
            },
        }


@dataclass(frozen=True)
class AuditSummary:
    """Aggregated ledger state and recent audit journal entries."""

    active_version: str
    active_revision: int
    active_weights: tuple[float, float, float, float]
    total_checkpoints: int
    frozen_checkpoints: int
    entries: tuple[dict, ...]
