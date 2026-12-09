"""Data contracts for system-adjudicated cross-slot specimen sharing and alerts."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SlotProfile:
    """Registered profile-notch slot with its family, wind zone, and native healthy volume."""

    slot_id: str
    profile_family: str
    wind_zone: str
    native_healthy_count: int = 0

    def __post_init__(self) -> None:
        if not self.slot_id.strip():
            raise ValueError("slot_id is required")
        if not self.profile_family.strip():
            raise ValueError("profile_family is required")
        if not self.wind_zone.strip():
            raise ValueError("wind_zone is required")
        if self.native_healthy_count < 0:
            raise ValueError("native_healthy_count must be >= 0")


@dataclass(frozen=True)
class ShareGroup:
    """Deterministic sharing group adjudicated by the system for one scarce target slot."""

    group_id: str
    target_slot_id: str
    member_slot_ids: tuple[str, ...]
    profile_family: str
    wind_zone: str
    rationale: str


@dataclass(frozen=True)
class ShareDecision:
    """Adjudication outcome describing whether and from where a slot may borrow specimens."""

    target_slot_id: str
    approved: bool
    group_id: str
    donor_slot_ids: tuple[str, ...] = field(default_factory=tuple)
    borrowed_count: int = 0
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SlotAlert:
    """Aging alert raised against one slot; refreshed (stale) once newer weights are published."""

    alert_id: str
    slot_id: str
    reason: str
    severity: str
    created_revision: int
    status: str
    refreshed_revision: int | None = None
