"""System-adjudicated slot sharing groups, deterministic borrowing, alerts, and single-flight replay.

The registry owns *how wide* a scarce profile-notch slot may borrow: only slots from the
same profile family and wind zone are grouped, group size is capped, and slots carrying an
active ozone-brittleness alert are never used as donors so a single contaminated slot cannot
mask or spread into other slots' rankings.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Generic, TypeVar

from gasket_fit_rank.curtain_req_in.contracts import GasketCandidate
from gasket_fit_rank.slot_share_registry.contracts import (
    ShareDecision,
    ShareGroup,
    SlotAlert,
    SlotProfile,
)

T = TypeVar("T")


class SingleFlightGuard(Generic[T]):
    """Collapse concurrent calls sharing one key so an in-slot retry is applied exactly once."""

    _MISSING = object()

    def __init__(self) -> None:
        self._locks: dict[str, threading.Lock] = {}
        self._results: dict[str, Any] = {}
        self._guard = threading.Lock()

    def _key_lock(self, key: str) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    def run_once(self, key: str, producer: Callable[[], T]) -> T:
        """Run producer at most once per key; concurrent waiters receive the cached result."""
        lock = self._key_lock(key)
        with lock:
            cached = self._results.get(key, self._MISSING)
            if cached is not self._MISSING:
                return cached
            result = producer()
            self._results[key] = result
            return result

    def clear(self, key: str | None = None) -> None:
        """Drop one cached result (or all) so a future call can re-execute."""
        with self._guard:
            if key is None:
                self._results.clear()
            else:
                self._results.pop(key, None)


class SlotShareRegistryService:
    """Adjudicates sharing groups, performs deterministic borrowing, and tracks slot alerts."""

    def __init__(
        self,
        min_healthy_samples: int = 8,
        max_group_slots: int = 3,
        max_borrow_ratio: float = 1.0,
    ) -> None:
        if min_healthy_samples <= 0:
            raise ValueError("min_healthy_samples must be > 0")
        if max_group_slots <= 1:
            raise ValueError("max_group_slots must be > 1")
        if max_borrow_ratio <= 0.0:
            raise ValueError("max_borrow_ratio must be > 0")
        self._min_healthy = min_healthy_samples
        self._max_group_slots = max_group_slots
        self._max_borrow_ratio = max_borrow_ratio
        self._slots: dict[str, SlotProfile] = {}
        self._native: dict[str, list[GasketCandidate]] = {}
        self._groups: dict[str, ShareGroup] = {}
        self._alerts: dict[str, SlotAlert] = {}
        self._single_flight: SingleFlightGuard[Any] = SingleFlightGuard()

    # ------------------------------------------------------------------ registration
    def register_slot(self, profile: SlotProfile) -> SlotProfile:
        """Register or replace a slot profile; native specimen storage is preserved."""
        self._slots[profile.slot_id] = profile
        self._native.setdefault(profile.slot_id, [])
        return profile

    def record_native_candidates(self, slot_id: str, candidates: list[GasketCandidate]) -> None:
        """Store a slot's own healthy specimens (window-admitted, non-padding)."""
        if not slot_id:
            raise ValueError("slot_id is required")
        bucket = self._native.setdefault(slot_id, [])
        existing = {(c.query_id, c.profile_id) for c in bucket}
        for cand in candidates:
            if cand.is_padding:
                continue
            ident = (cand.query_id, cand.profile_id)
            if ident not in existing:
                bucket.append(cand)
                existing.add(ident)

    def get_slot(self, slot_id: str) -> SlotProfile | None:
        return self._slots.get(slot_id)

    def native_candidates(self, slot_id: str) -> tuple[GasketCandidate, ...]:
        return tuple(self._native.get(slot_id, ()))

    # ------------------------------------------------------------------ adjudication
    def _eligible_donors(self, target: SlotProfile) -> list[SlotProfile]:
        blocked = {a.slot_id for a in self._alerts.values() if a.status == "active"}
        donors = [
            slot
            for slot in self._slots.values()
            if slot.slot_id != target.slot_id
            and slot.profile_family == target.profile_family
            and slot.wind_zone == target.wind_zone
            and slot.native_healthy_count > 0
            and slot.slot_id not in blocked
        ]
        return sorted(donors, key=lambda s: (-s.native_healthy_count, s.slot_id))

    def adjudicate_sharing(self, target_slot_id: str) -> ShareDecision:
        """Decide the sharing group for a target slot; deterministic and alert-aware."""
        target = self._slots.get(target_slot_id)
        if target is None:
            return ShareDecision(
                target_slot_id=target_slot_id,
                approved=False,
                group_id="",
                reasons=("slot_not_registered",),
            )

        donors = self._eligible_donors(target)
        if target.native_healthy_count >= self._min_healthy:
            return ShareDecision(
                target_slot_id=target_slot_id,
                approved=False,
                group_id="",
                reasons=("native_sample_volume_sufficient",),
            )
        if not donors:
            return ShareDecision(
                target_slot_id=target_slot_id,
                approved=False,
                group_id="",
                reasons=("no_healthy_donor_in_family_wind_zone",),
            )

        capped_donors = donors[: self._max_group_slots - 1]
        members = tuple([target_slot_id] + [d.slot_id for d in capped_donors])
        group_id = f"share-{target.profile_family}-{target.wind_zone}-" + "_".join(
            sorted(members)
        )
        group = ShareGroup(
            group_id=group_id,
            target_slot_id=target_slot_id,
            member_slot_ids=members,
            profile_family=target.profile_family,
            wind_zone=target.wind_zone,
            rationale="same_profile_family_and_wind_zone",
        )
        self._groups[group_id] = group
        return ShareDecision(
            target_slot_id=target_slot_id,
            approved=True,
            group_id=group_id,
            donor_slot_ids=tuple(d.slot_id for d in capped_donors),
            reasons=("native_sample_volume_below_floor",),
        )

    def get_share_group(self, group_id: str) -> ShareGroup | None:
        return self._groups.get(group_id)

    # ------------------------------------------------------------------ borrowing
    def borrow_candidates(
        self,
        target_slot_id: str,
        decision: ShareDecision,
    ) -> tuple[GasketCandidate, ...]:
        """Materialize deterministic, provenance-tagged borrowed specimens for a target slot."""
        if not decision.approved or decision.target_slot_id != target_slot_id:
            return ()
        target = self._slots.get(target_slot_id)
        if target is None:
            return ()
        native_n = target.native_healthy_count
        cap = max(1, int(round(native_n * self._max_borrow_ratio)))
        if native_n == 0:
            cap = self._min_healthy
        borrowed: list[GasketCandidate] = []
        for donor_id in decision.donor_slot_ids:
            if len(borrowed) >= cap:
                break
            pool = sorted(self._native.get(donor_id, ()), key=lambda c: (c.query_id, c.profile_id))
            for cand in pool:
                if len(borrowed) >= cap:
                    break
                borrowed.append(
                    GasketCandidate(
                        query_id=cand.query_id,
                        profile_id=cand.profile_id,
                        event_ts_ms=cand.event_ts_ms,
                        shore_hardness=cand.shore_hardness,
                        compression_set_pct=cand.compression_set_pct,
                        wind_load_kpa=cand.wind_load_kpa,
                        uv_aging_margin=cand.uv_aging_margin,
                        fit_relevance=cand.fit_relevance,
                        shard_id=cand.shard_id,
                        is_padding=False,
                        slot_id=target_slot_id,
                        origin_slot_id=donor_id,
                        is_borrowed=True,
                    )
                )
        return tuple(borrowed)

    # ------------------------------------------------------------------ alerts
    def raise_alert(
        self,
        slot_id: str,
        reason: str,
        severity: str,
        created_revision: int,
    ) -> SlotAlert:
        """Register or re-open an aging alert against a slot at the given policy revision."""
        alert_id = f"alert-{slot_id}-{reason}"
        alert = SlotAlert(
            alert_id=alert_id,
            slot_id=slot_id,
            reason=reason,
            severity=severity,
            created_revision=created_revision,
            status="active",
        )
        self._alerts[alert_id] = alert
        return alert

    def refresh_alerts_for_revision(self, current_revision: int) -> list[SlotAlert]:
        """Mark alerts created at older revisions stale once newer ranking weights are published."""
        refreshed: list[SlotAlert] = []
        for alert_id, alert in list(self._alerts.items()):
            if alert.status == "active" and current_revision > alert.created_revision:
                updated = SlotAlert(
                    alert_id=alert.alert_id,
                    slot_id=alert.slot_id,
                    reason=alert.reason,
                    severity=alert.severity,
                    created_revision=alert.created_revision,
                    status="stale",
                    refreshed_revision=current_revision,
                )
                self._alerts[alert_id] = updated
                refreshed.append(updated)
        return refreshed

    def list_alerts(self, slot_id: str | None = None, active_only: bool = False) -> tuple[SlotAlert, ...]:
        alerts = [a for a in self._alerts.values() if slot_id is None or a.slot_id == slot_id]
        if active_only:
            alerts = [a for a in alerts if a.status == "active"]
        return tuple(sorted(alerts, key=lambda a: (a.slot_id, a.alert_id)))

    def has_active_alert(self, slot_id: str) -> bool:
        return any(a.slot_id == slot_id and a.status == "active" for a in self._alerts.values())

    # ------------------------------------------------------------------ single flight
    def run_batch_once(self, key: str, producer: Callable[[], T]) -> T:
        """Ensure a concurrent in-slot batch retry executes the producer exactly once."""
        return self._single_flight.run_once(key, producer)

    def clear_replay_cache(self, key: str | None = None) -> None:
        self._single_flight.clear(key)
