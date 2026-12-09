"""Unit tests for system-adjudicated slot sharing, borrowing, alerts, and single-flight retry."""

from __future__ import annotations

import threading
import unittest

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)
from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService
from gasket_fit_rank.profile_tree_red import ProfileTreeRedService
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService
from gasket_fit_rank.seal_weight_accum import SealWeightAccumService
from gasket_fit_rank.shore_pad_filter import ShorePadFilterService
from gasket_fit_rank.slot_share_registry import (
    SingleFlightGuard,
    ShareDecision,
    SlotProfile,
    SlotShareRegistryService,
)
from gasket_fit_rank.weather_drift_gate import GateThresholds, WeatherDriftGateService


def _cand(slot: str, q: str, p: str, uv: float = 60.0, comp: float = 20.0, rel: float = 1.0) -> GasketCandidate:
    return GasketCandidate(
        query_id=q,
        profile_id=p,
        event_ts_ms=1500,
        shore_hardness=64.0,
        compression_set_pct=comp,
        wind_load_kpa=3.2,
        uv_aging_margin=uv,
        fit_relevance=rel,
        slot_id=slot,
    )


class TestSlotShareRegistry(unittest.TestCase):
    """Tests for sharing-group adjudication, deterministic borrowing, and alert state."""

    def setUp(self) -> None:
        self.registry = SlotShareRegistryService(min_healthy_samples=4, max_group_slots=3)
        self.registry.register_slot(SlotProfile("slot-scarce", "EPDM-A", "WZ1", native_healthy_count=2))
        self.registry.register_slot(SlotProfile("slot-rich-1", "EPDM-A", "WZ1", native_healthy_count=10))
        self.registry.register_slot(SlotProfile("slot-rich-2", "EPDM-A", "WZ1", native_healthy_count=8))
        self.registry.register_slot(SlotProfile("slot-other-family", "EPDM-B", "WZ1", native_healthy_count=9))
        self.registry.register_slot(SlotProfile("slot-other-zone", "EPDM-A", "WZ9", native_healthy_count=9))

    def test_sharing_approved_only_within_family_and_wind_zone(self) -> None:
        decision = self.registry.adjudicate_sharing("slot-scarce")
        self.assertTrue(decision.approved)
        self.assertEqual(set(decision.donor_slot_ids), {"slot-rich-1", "slot-rich-2"})
        self.assertNotIn("slot-other-family", decision.donor_slot_ids)
        self.assertNotIn("slot-other-zone", decision.donor_slot_ids)
        self.assertTrue(decision.group_id.startswith("share-EPDM-A-WZ1-"))

    def test_sufficient_native_volume_disables_borrowing(self) -> None:
        self.registry.register_slot(SlotProfile("slot-full", "EPDM-A", "WZ1", native_healthy_count=20))
        decision = self.registry.adjudicate_sharing("slot-full")
        self.assertFalse(decision.approved)
        self.assertEqual(decision.reasons, ("native_sample_volume_sufficient",))

    def test_group_size_is_capped_even_with_many_donors(self) -> None:
        for idx in range(4):
            self.registry.register_slot(
                SlotProfile(f"slot-extra-{idx}", "EPDM-A", "WZ1", native_healthy_count=6)
            )
        decision = self.registry.adjudicate_sharing("slot-scarce")
        self.assertTrue(decision.approved)
        # target + at most max_group_slots - 1 donors
        self.assertLessEqual(len(decision.donor_slot_ids), 2)

    def test_alerted_slot_is_excluded_as_donor(self) -> None:
        self.registry.raise_alert("slot-rich-1", "ozone_brittleness", "critical", created_revision=1)
        decision = self.registry.adjudicate_sharing("slot-scarce")
        self.assertTrue(decision.approved)
        self.assertNotIn("slot-rich-1", decision.donor_slot_ids)
        self.assertIn("slot-rich-2", decision.donor_slot_ids)

    def test_borrowed_candidates_carry_provenance_and_are_deterministic(self) -> None:
        donor_cands = [_cand("slot-rich-1", f"Q{i}", f"P{i}") for i in range(6)]
        self.registry.record_native_candidates("slot-rich-1", donor_cands)
        decision = self.registry.adjudicate_sharing("slot-scarce")
        first = self.registry.borrow_candidates("slot-scarce", decision)
        second = self.registry.borrow_candidates("slot-scarce", decision)
        self.assertEqual(first, second)
        self.assertTrue(first)
        self.assertTrue(all(c.is_borrowed and c.slot_id == "slot-scarce" for c in first))
        self.assertTrue(all(c.origin_slot_id == "slot-rich-1" or c.origin_slot_id == "slot-rich-2" for c in first))

    def test_alerts_refresh_once_newer_weights_published(self) -> None:
        alert = self.registry.raise_alert("slot-rich-1", "ozone_brittleness", "critical", created_revision=3)
        self.assertEqual(alert.status, "active")
        refreshed = self.registry.refresh_alerts_for_revision(4)
        self.assertEqual(len(refreshed), 1)
        self.assertEqual(refreshed[0].status, "stale")
        self.assertEqual(refreshed[0].refreshed_revision, 4)
        self.assertFalse(self.registry.has_active_alert("slot-rich-1"))
        # An alert at the same revision is not refreshed.
        self.registry.raise_alert("slot-rich-2", "ozone_brittleness", "critical", created_revision=4)
        self.assertEqual(self.registry.refresh_alerts_for_revision(4), [])


class TestSingleFlightGuard(unittest.TestCase):
    """The in-slot concurrent retry must execute the producer exactly once."""

    def test_concurrent_callers_share_single_execution(self) -> None:
        guard: SingleFlightGuard[int] = SingleFlightGuard()
        counter = {"calls": 0}
        lock = threading.Lock()

        def producer() -> int:
            with lock:
                counter["calls"] += 1
            return 42

        results: list[int] = []
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            results.append(guard.run_once("batch-1:slot-1", producer))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(counter["calls"], 1)
        self.assertEqual(results, [42] * 8)

    def test_clear_allows_re_execution(self) -> None:
        guard: SingleFlightGuard[int] = SingleFlightGuard()
        calls = {"n": 0}

        def producer() -> int:
            calls["n"] += 1
            return calls["n"]

        self.assertEqual(guard.run_once("k", producer), 1)
        self.assertEqual(guard.run_once("k", producer), 1)
        guard.clear("k")
        self.assertEqual(guard.run_once("k", producer), 2)


class TestSharingPipelineIntegration(unittest.TestCase):
    """End-to-end sharing behavior through the reconciliation pipeline."""

    def setUp(self) -> None:
        self.registry = SlotShareRegistryService(min_healthy_samples=4, max_group_slots=3)
        self.svc = SealReconcileLogService(
            ledger=GasketCkptWalService(":memory:"),
            ingestor=CurtainReqInService(),
            normalizer=ShorePadFilterService(),
            reducer=ProfileTreeRedService(),
            accumulator=SealWeightAccumService(ProfileTreeRedService()),
            drift_gate=WeatherDriftGateService(GateThresholds()),
            share_registry=self.registry,
        )
        self.win = WindowSpec(1000, 2000, 500)

    def tearDown(self) -> None:
        self.svc.close()

    def _native_batch(self, slot: str, batch_id: str, n: int) -> CurtainQueryBatch:
        cands = tuple(
            _cand(slot, f"{slot}-Q{i}", f"P{i % 3}", uv=55.0 + i, rel=1.0 if i % 2 == 0 else 0.3)
            for i in range(n)
        )
        return CurtainQueryBatch(batch_id, "v1.0.0", self.win, cands)

    def test_borrowed_ozone_spike_does_not_falsely_block_target_slot(self) -> None:
        self.registry.register_slot(SlotProfile("slot-target", "EPDM-A", "WZ1", native_healthy_count=2))
        self.registry.register_slot(SlotProfile("slot-donor", "EPDM-A", "WZ1", native_healthy_count=8))
        donor_healthy = [_cand("slot-donor", f"DQ{i}", f"DP{i}") for i in range(8)]
        self.registry.record_native_candidates("slot-donor", donor_healthy)

        # One donated specimen carries ozone brittleness (low UV margin).
        brittle = _cand("slot-donor", "DQ-BAD", "DP-BAD", uv=4.0, comp=70.0, rel=0.2)
        self.registry.record_native_candidates("slot-donor", [brittle])

        target_batch = self._native_batch("slot-target", "B-SHARE", 2)
        report = self.svc.process_batch(
            target_batch, target_slot_id="slot-target", enable_sharing=True
        )
        self.assertTrue(report.borrowed_count > 0)
        self.assertNotEqual(report.gate_decision, "quarantine_block")
        # Donor brittleness is isolated, but never counted against the target's native ratio.
        audit = self.svc.ledger.list_audit_entries(limit=1)[0]
        self.assertGreaterEqual(audit["summary"]["borrowed_count"], 1)
        self.assertTrue(self.registry.has_active_alert("slot-donor"))

    def test_split_healthy_group_in_disordered_batches_matches_single_submission(self) -> None:
        # Build one healthy shared specimen pool, then submit it whole vs split/shuffled.
        cands = [
            _cand("slot-x", f"Q{q}", f"P{p}", uv=50.0 + q + p, rel=1.0 if p == 0 else 0.4)
            for q in range(6)
            for p in range(3)
        ]
        whole = CurtainQueryBatch("B-WHOLE", "v1.0.0", self.win, tuple(cands))

        split_a = CurtainQueryBatch("B-SPLIT-A", "v1.0.0", self.win, tuple(cands[:9]))
        split_b = CurtainQueryBatch("B-SPLIT-B", "v1.0.0", self.win, tuple(cands[9:]))

        policy = self.svc.ledger.get_active_policy()
        ing = self.svc.ingestor
        filt = self.svc.normalizer
        red = self.svc.reducer
        acc = self.svc.accumulator

        f_whole = filt.normalize_slices(ing.slice_into_micro_batches(whole, queries_per_slice=6).slices, policy)
        step_whole = acc.apply_batch_reductions([red.reduce_slice(s, policy) for s in f_whole.slices], policy)

        ing_a = ing.slice_into_micro_batches(split_a, queries_per_slice=2)
        ing_b = ing.slice_into_micro_batches(split_b, queries_per_slice=2)
        # Cross-batch normalization must reuse the merged whole-pool channel statistics.
        sum_a = filt.summarize_shard_moments(
            [c for sl in ing_a.slices for c in sl.candidates], "split-a"
        )
        sum_b = filt.summarize_shard_moments(
            [c for sl in ing_b.slices for c in sl.candidates], "split-b"
        )
        merged_stats = filt.merge_channel_stats([sum_a, sum_b], min_scale_floor=policy.min_scale_floor)
        fa = filt.normalize_slices(ing_a.slices, policy, reference_stats=merged_stats)
        fb = filt.normalize_slices(ing_b.slices, policy, reference_stats=merged_stats)
        reds = [red.reduce_slice(s, policy) for s in fa.slices]
        reds.extend(red.reduce_slice(s, policy) for s in reversed(fb.slices))
        step_split = acc.apply_batch_reductions(reds, policy)

        self.assertEqual(step_whole.new_weights, step_split.new_weights)
        self.assertEqual(step_whole.mean_loss, step_split.mean_loss)

    def test_constant_channel_is_flagged_and_contributes_no_gradient(self) -> None:
        cands = tuple(
            GasketCandidate(
                query_id=f"Q{i}",
                profile_id=f"P{i}",
                event_ts_ms=1500,
                shore_hardness=70.0,  # constant across all candidates
                compression_set_pct=18.0 + i,
                wind_load_kpa=3.0 + i * 0.2,
                uv_aging_margin=60.0 + i,
                fit_relevance=1.0 if i % 2 == 0 else 0.3,
                slot_id="slot-const",
            )
            for i in range(5)
        )
        batch = CurtainQueryBatch("B-CONST", "v1.0.0", self.win, cands)
        report = self.svc.process_batch(batch)
        self.assertTrue(report.constant_channels[0])
        self.assertFalse(any(report.constant_channels[1:]))
        # A constant channel normalizes to zero for every candidate, hence zero gradient there.
        policy = self.svc.ledger.get_active_policy()
        filtered = self.svc.normalizer.normalize_slices(
            self.svc.ingestor.slice_into_micro_batches(batch).slices, policy
        )
        reduction = self.svc.reducer.reduce_slice(filtered.slices[0], policy)
        self.assertEqual(float(reduction.grad_sum[0]), 0.0)

    def test_concurrent_retry_commits_once_through_pipeline(self) -> None:
        self.registry.register_slot(SlotProfile("slot-retry", "EPDM-A", "WZ1", native_healthy_count=6))
        batch = self._native_batch("slot-retry", "B-RETRY", 6)
        barrier = threading.Barrier(5)
        reports: list = []
        errors: list[Exception] = []

        def worker() -> None:
            barrier.wait()
            try:
                reports.append(
                    self.svc.process_batch(
                        batch, target_slot_id="slot-retry", enable_sharing=True
                    )
                )
            except Exception as exc:  # pragma: no cover - surfaced via assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        # Single-flight: every waiter receives the identical first-run report object.
        self.assertEqual(len({id(r) for r in reports}), 1)
        self.assertEqual(len(reports), 5)
        self.assertFalse(reports[0].deduplicated)
        self.assertEqual(len({r.new_weights for r in reports}), 1)
        self.assertEqual(self.svc.get_state_snapshot()["total_checkpoints"], 1)


if __name__ == "__main__":
    unittest.main()
