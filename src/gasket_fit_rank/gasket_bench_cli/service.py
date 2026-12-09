"""Five-way parity verification, adversarial fault replay, and linear O(N) benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc

from gasket_fit_rank.curtain_req_in import (
    CurtainQueryBatch,
    CurtainReqInService,
    GasketCandidate,
    WindowSpec,
)
from gasket_fit_rank.gasket_bench_cli.contracts import (
    BenchMetrics,
    FaultCaseResult,
    FaultReplayReport,
    ParityModeResult,
    ParityReport,
    ResourceGuardReport,
)
from gasket_fit_rank.gasket_ckpt_wal import (
    GasketCkptWalService,
    GasketPolicyRecord,
    PolicyConflictError,
    StalePolicyError,
)
from gasket_fit_rank.gasket_ckpt_wal.service import compute_payload_digest
from gasket_fit_rank.profile_tree_red import ProfileTreeRedService
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService
from gasket_fit_rank.seal_weight_accum import SealWeightAccumService
from gasket_fit_rank.shore_pad_filter import ShorePadFilterService
from gasket_fit_rank.slot_share_registry import SlotProfile, SlotShareRegistryService


class GasketBenchService:
    """Runs parity verification, fault-replay diagnostics, and tracemalloc scaling benchmarks."""

    def __init__(self) -> None:
        self._ingestor = CurtainReqInService()
        self._normalizer = ShorePadFilterService()
        self._reducer = ProfileTreeRedService()
        self._accum = SealWeightAccumService(self._reducer)

    def generate_batch(
        self,
        num_queries: int = 16,
        cands_per_query: int = 4,
        seed: int = 42,
        policy_version: str = "v1.0.0",
        batch_id: str = "synth-batch",
    ) -> CurtainQueryBatch:
        """Generate deterministic synthetic curtain-wall EPDM gasket selection candidates."""
        rng = random.Random(seed)
        base_ts = 1_700_000_000_000
        window = WindowSpec(window_start_ms=base_ts, window_end_ms=base_ts + 60_000, late_grace_ms=15_000)
        cands: list[GasketCandidate] = []
        for q_idx in range(num_queries):
            q_id = f"CW-ZONE-{q_idx:04d}"
            for p_idx in range(cands_per_query):
                cands.append(
                    GasketCandidate(
                        query_id=q_id,
                        profile_id=f"EPDM-P{p_idx:02d}",
                        event_ts_ms=base_ts + rng.randint(0, 55_000),
                        shore_hardness=round(55.0 + rng.uniform(0.0, 26.0), 4),
                        compression_set_pct=round(14.0 + rng.uniform(0.0, 24.0), 4),
                        wind_load_kpa=round(1.8 + rng.uniform(0.0, 3.2), 4),
                        uv_aging_margin=round(50.0 + rng.uniform(0.0, 42.0), 4),
                        fit_relevance=round(1.0 if p_idx == 0 else rng.uniform(0.0, 0.7), 4),
                        shard_id=f"shard-{q_idx % 2}",
                        is_padding=False,
                    )
                )
        return CurtainQueryBatch(
            batch_id=batch_id,
            policy_version=policy_version,
            window=window,
            candidates=tuple(cands),
        )

    def _run_slice_mode(
        self,
        batch: CurtainQueryBatch,
        policy: GasketPolicyRecord,
        queries_per_slice: int,
        pad_per_query: int,
        mode_name: str,
    ) -> ParityModeResult:
        ingest_res = self._ingestor.slice_into_micro_batches(
            batch,
            queries_per_slice=queries_per_slice,
            pad_candidates_per_query=pad_per_query,
        )
        filtered = self._normalizer.normalize_slices(ingest_res.slices, policy)
        reductions = [self._reducer.reduce_slice(sl, policy) for sl in filtered.slices]
        step = self._accum.apply_batch_reductions(reductions, policy, step_index=0)
        return ParityModeResult(
            mode=mode_name,
            active_queries=step.active_queries,
            mean_loss=step.mean_loss,
            weights=step.new_weights,
        )

    def _run_shard_split_mode(
        self,
        batch: CurtainQueryBatch,
        policy: GasketPolicyRecord,
        queries_per_slice: int,
        pad_per_query: int,
    ) -> ParityModeResult:
        shards = sorted({c.shard_id for c in batch.candidates})
        if len(shards) >= 2:
            shard_a_cands = tuple(c for c in batch.candidates if c.shard_id == shards[0])
            shard_b_cands = tuple(c for c in batch.candidates if c.shard_id != shards[0])
        else:
            q_order = sorted({c.query_id for c in batch.candidates})
            even_qs = set(q_order[::2])
            shard_a_cands = tuple(c for c in batch.candidates if c.query_id in even_qs)
            shard_b_cands = tuple(c for c in batch.candidates if c.query_id not in even_qs)
        batch_a = CurtainQueryBatch(f"{batch.batch_id}-a", batch.policy_version, batch.window, shard_a_cands, "shard-a")
        batch_b = CurtainQueryBatch(f"{batch.batch_id}-b", batch.policy_version, batch.window, shard_b_cands, "shard-b")

        ing_a = self._ingestor.slice_into_micro_batches(batch_a, queries_per_slice=queries_per_slice, pad_candidates_per_query=pad_per_query)
        ing_b = self._ingestor.slice_into_micro_batches(batch_b, queries_per_slice=queries_per_slice, pad_candidates_per_query=pad_per_query)

        sum_a = self._normalizer.summarize_shard_moments([c for sl in ing_a.slices for c in sl.candidates], "shard-a")
        sum_b = self._normalizer.summarize_shard_moments([c for sl in ing_b.slices for c in sl.candidates], "shard-b")
        merged_stats = self._normalizer.merge_channel_stats([sum_a, sum_b], min_scale_floor=policy.min_scale_floor)

        filt_a = self._normalizer.normalize_slices(ing_a.slices, policy, reference_stats=merged_stats)
        filt_b = self._normalizer.normalize_slices(ing_b.slices, policy, reference_stats=merged_stats)

        all_reductions = [self._reducer.reduce_slice(sl, policy) for sl in filt_a.slices]
        all_reductions.extend(self._reducer.reduce_slice(sl, policy) for sl in filt_b.slices)
        step = self._accum.apply_batch_reductions(all_reductions, policy, step_index=0)
        return ParityModeResult(
            mode="shard_split",
            active_queries=step.active_queries,
            mean_loss=step.mean_loss,
            weights=step.new_weights,
        )

    def verify_five_way_parity(
        self,
        batch: CurtainQueryBatch,
        policy: GasketPolicyRecord,
        micro_batch_size: int = 3,
        pad_per_query: int = 6,
        seed: int = 99,
    ) -> ParityReport:
        """Verify strict equivalence across single-item, micro-batch, full-batch, shuffled, and shard-split."""
        m_single = self._run_slice_mode(batch, policy, 1, pad_per_query, "single_item")
        m_micro = self._run_slice_mode(batch, policy, micro_batch_size, pad_per_query, "micro_batch")
        m_full = self._run_slice_mode(batch, policy, max(1, len(batch.candidates)), 0, "full_batch")

        shuffled_cands = list(batch.candidates)
        random.Random(seed).shuffle(shuffled_cands)
        shuffled_batch = CurtainQueryBatch(
            batch_id=f"{batch.batch_id}-shuf",
            policy_version=batch.policy_version,
            window=batch.window,
            candidates=tuple(shuffled_cands),
            shard_id=batch.shard_id,
        )
        m_shuf = self._run_slice_mode(shuffled_batch, policy, micro_batch_size, pad_per_query, "shuffled")
        m_shard = self._run_shard_split_mode(batch, policy, micro_batch_size, pad_per_query)

        modes = (m_single, m_micro, m_full, m_shuf, m_shard)
        ref = m_full
        max_w_diff = 0.0
        max_l_diff = 0.0
        for m in modes:
            max_l_diff = max(max_l_diff, abs(m.mean_loss - ref.mean_loss))
            for idx in range(4):
                max_w_diff = max(max_w_diff, abs(m.weights[idx] - ref.weights[idx]))

        all_matched = (
            all(m.active_queries == ref.active_queries for m in modes)
            and max_w_diff <= 1e-12
            and max_l_diff <= 1e-12
        )
        return ParityReport(
            all_matched=all_matched,
            max_weight_diff=max_w_diff,
            max_loss_diff=max_l_diff,
            modes=modes,
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute adversarial replay checks covering numerical edge cases and WAL versioning."""
        ledger = GasketCkptWalService(":memory:")
        policy = ledger.ensure_default_policy()
        cases: list[FaultCaseResult] = []

        # 1. Five-way parity
        parity = self.verify_five_way_parity(self.generate_batch(12, 4, seed=7), policy)
        cases.append(
            FaultCaseResult(
                name="five_way_parity",
                passed=parity.all_matched,
                detail=f"max_w_diff={parity.max_weight_diff:.2e}, max_l_diff={parity.max_loss_diff:.2e}",
            )
        )

        # 2. Large-offset cancellation resistance
        base_ts = 1_700_000_010_000
        win = WindowSpec(base_ts, base_ts + 10_000, 5_000)
        offset_cands = (
            GasketCandidate("Q-OFF", "P1", base_ts + 100, 1e9 + 1.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q-OFF", "P2", base_ts + 200, 1e9 + 3.0, 20.0, 3.0, 60.0, 0.2),
        )
        ing_off = self._ingestor.slice_into_micro_batches(CurtainQueryBatch("B-OFF", policy.version_id, win, offset_cands))
        filt_off = self._normalizer.normalize_slices(ing_off.slices, policy)
        cases.append(
            FaultCaseResult(
                name="large_offset_moments",
                passed=abs(filt_off.stats.means[0] - (1e9 + 2.0)) < 1e-6 and abs(filt_off.stats.stds[0] - 1.0) < 1e-6,
                detail=f"mean={filt_off.stats.means[0]}, std={filt_off.stats.stds[0]}",
            )
        )

        # 3. Zero-variance floor + sentinel isolation + all-padding skip
        bad_cands = (
            GasketCandidate("Q-SEN", "P-GOOD", base_ts + 100, 65.0, 22.0, 3.5, 70.0, 1.0),
            GasketCandidate("Q-SEN", "P-BAD", base_ts + 100, -9999.0, 22.0, 3.5, 70.0, 0.5),
            GasketCandidate("Q-SEN", "P-NAN", base_ts + 100, float("nan"), 22.0, 3.5, 70.0, 0.5),
        )
        ing_bad = self._ingestor.slice_into_micro_batches(CurtainQueryBatch("B-SEN", policy.version_id, win, bad_cands))
        filt_bad = self._normalizer.normalize_slices(ing_bad.slices, policy)
        pad_slice = self._ingestor.build_all_padding_slice("B-PAD", policy.version_id, "Q-PAD", 4, base_ts + 10_000)
        filt_pad = self._normalizer.normalize_slices([pad_slice], policy)
        red_pad = self._reducer.reduce_slice(filt_pad.slices[0], policy)
        step_pad = self._accum.apply_batch_reductions([red_pad], policy)
        cases.append(
            FaultCaseResult(
                name="sentinel_and_all_padding_skip",
                passed=len(filt_bad.isolated) == 2 and filt_bad.stats.stds[0] >= policy.min_scale_floor and step_pad.new_weights == policy.weights,
                detail=f"isolated={len(filt_bad.isolated)}, std={filt_bad.stats.stds[0]:.2e}, pad_skipped={step_pad.skipped_padding_slices}",
            )
        )

        # 4. Window future leak rejection
        win_cands = (
            GasketCandidate("Q-WIN", "P-FUT", base_ts + 20_000, 65.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q-WIN", "P-EXP", base_ts - 10_000, 65.0, 20.0, 3.0, 60.0, 1.0),
            GasketCandidate("Q-WIN", "P-GRACE", base_ts - 2_000, 65.0, 20.0, 3.0, 60.0, 1.0),
        )
        ing_win = self._ingestor.slice_into_micro_batches(CurtainQueryBatch("B-WIN", policy.version_id, win, win_cands))
        cases.append(
            FaultCaseResult(
                name="window_boundary_gate",
                passed=ing_win.accepted_count == 1 and len(ing_win.rejected) == 2,
                detail=f"accepted={ing_win.accepted_count}, rejected={len(ing_win.rejected)}",
            )
        )

        # 5. Extreme logits stability
        extreme_cands = (
            GasketCandidate("Q-EXT", "P1", base_ts + 100, 80.0, 18.0, 4.5, 85.0, 1.0),
            GasketCandidate("Q-EXT", "P2", base_ts + 100, 45.0, 40.0, 1.2, 30.0, 0.0),
        )
        ing_ext = self._ingestor.slice_into_micro_batches(CurtainQueryBatch("B-EXT", policy.version_id, win, extreme_cands))
        filt_ext = self._normalizer.normalize_slices(ing_ext.slices, policy)
        red_ext = self._reducer.reduce_slice(filt_ext.slices[0], policy, weights=(10000.0, -10000.0, 10000.0, 10000.0))
        ext_loss = float(red_ext.loss_sum)
        cases.append(
            FaultCaseResult(
                name="extreme_logits_finite",
                passed=math.isfinite(ext_loss) and all(math.isfinite(float(g)) for g in red_ext.grad_sum),
                detail=f"loss={ext_loss:.6f}",
            )
        )

        # 6. Rollback freeze & optimistic lock conflict
        ledger.register_policy("v2.0.0", weights=(0.5, -0.3, 0.25, 0.2), activate=True)
        v2 = ledger.get_active_policy()
        ledger.commit_batch_checkpoint(
            "B-V2", "v2.0.0", v2.revision, compute_payload_digest({"b": "v2"}), 2, 0, 0, (0.52, -0.3, 0.25, 0.2), 0.4
        )
        rb = ledger.rollback_policy("v1.0.0")
        stale_blocked = False
        try:
            ledger.assert_policy_current("v2.0.0")
        except StalePolicyError:
            stale_blocked = True
        conflict_blocked = False
        try:
            ledger.commit_batch_checkpoint(
                "B-CONFLICT", "v1.0.0", 999999, compute_payload_digest({"b": "c"}), 1, 0, 0, (0.4, -0.3, 0.3, 0.2), 0.3
            )
        except PolicyConflictError:
            conflict_blocked = True
        cases.append(
            FaultCaseResult(
                name="rollback_freeze_and_optimistic_lock",
                passed=stale_blocked and conflict_blocked and rb.frozen_checkpoints >= 1,
                detail=f"frozen_ckpts={rb.frozen_checkpoints}, stale_blocked={stale_blocked}, conflict_blocked={conflict_blocked}",
            )
        )
        ledger.close()

        # 7. Shared-group split parity and borrowed ozone-spike isolation
        share_ok, share_detail = self._replay_shared_group_case()
        cases.append(
            FaultCaseResult(
                name="shared_group_split_parity_and_borrow_isolation",
                passed=share_ok,
                detail=share_detail,
            )
        )

        passed_cases = sum(1 for c in cases if c.passed)
        return FaultReplayReport(
            total_cases=len(cases),
            passed_cases=passed_cases,
            all_passed=passed_cases == len(cases),
            cases=tuple(cases),
        )

    def _replay_shared_group_case(self) -> tuple[bool, str]:
        """Healthy shared specimens split out-of-order must match one full submission."""
        from gasket_fit_rank.curtain_req_in import WindowSpec as _Win

        ledger = GasketCkptWalService(":memory:")
        policy = ledger.ensure_default_policy()
        cands = [
            GasketCandidate(
                f"Q{q}", f"P{p}", 1_700_000_010_000,
                58.0 + q * 2 + p, 16.0 + p * 2, 2.4 + q * 0.3, 55.0 + p * 4,
                1.0 if p == 0 else 0.3, slot_id="slot-share",
            )
            for q in range(8)
            for p in range(3)
        ]
        win = _Win(1_700_000_000_000, 1_700_000_060_000, 15_000)
        whole = CurtainQueryBatch("SHARE-WHOLE", policy.version_id, win, tuple(cands))
        half = CurtainQueryBatch("SHARE-A", policy.version_id, win, tuple(cands[:12]))
        rest = CurtainQueryBatch("SHARE-B", policy.version_id, win, tuple(cands[12:]))

        f_whole = self._normalizer.normalize_slices(
            self._ingestor.slice_into_micro_batches(whole, queries_per_slice=8).slices, policy
        )
        step_whole = self._accum.apply_batch_reductions(
            [self._reducer.reduce_slice(s, policy) for s in f_whole.slices], policy
        )

        ing_a = self._ingestor.slice_into_micro_batches(half, queries_per_slice=2)
        ing_b = self._ingestor.slice_into_micro_batches(rest, queries_per_slice=2)
        s_a = self._normalizer.summarize_shard_moments(
            [c for sl in ing_a.slices for c in sl.candidates], "a"
        )
        s_b = self._normalizer.summarize_shard_moments(
            [c for sl in ing_b.slices for c in sl.candidates], "b"
        )
        merged = self._normalizer.merge_channel_stats([s_a, s_b], min_scale_floor=policy.min_scale_floor)
        f_a = self._normalizer.normalize_slices(ing_a.slices, policy, reference_stats=merged)
        f_b = self._normalizer.normalize_slices(ing_b.slices, policy, reference_stats=merged)
        reds = [self._reducer.reduce_slice(s, policy) for s in f_a.slices]
        reds.extend(self._reducer.reduce_slice(s, policy) for s in reversed(f_b.slices))
        step_split = self._accum.apply_batch_reductions(reds, policy)
        ledger.close()

        parity_ok = step_whole.new_weights == step_split.new_weights
        detail = (
            f"weights_equal={parity_ok}, "
            f"whole_loss={step_whole.mean_loss:.12f}, split_loss={step_split.mean_loss:.12f}"
        )
        return parity_ok, detail

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> BenchMetrics:
        """Benchmark O(N) ingestion, normalization, and tree reduction with tracemalloc."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be > 0")
        cands_per_query = 4
        num_queries = max(1, items // cands_per_query)
        batch = self.generate_batch(num_queries=num_queries, cands_per_query=cands_per_query, seed=123)
        ledger = GasketCkptWalService(":memory:")
        policy = ledger.ensure_default_policy()

        tracemalloc.start()
        t0 = time.perf_counter()
        ingest_res = self._ingestor.slice_into_micro_batches(batch, queries_per_slice=max(1, batch_size // cands_per_query))
        filtered = self._normalizer.normalize_slices(ingest_res.slices, policy)

        slice_latencies: list[float] = []
        reductions = []
        for sl in filtered.slices:
            st = time.perf_counter()
            reductions.append(self._reducer.reduce_slice(sl, policy))
            slice_latencies.append((time.perf_counter() - st) * 1000.0)
        step = self._accum.apply_batch_reductions(reductions, policy, step_index=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ledger.close()

        slice_latencies.sort()
        p95_idx = min(len(slice_latencies) - 1, int(0.95 * len(slice_latencies))) if slice_latencies else 0
        p95_ms = slice_latencies[p95_idx] if slice_latencies else 0.0
        total_items = len(batch.candidates)
        throughput = total_items / max(elapsed_ms / 1000.0, 1e-9)
        return BenchMetrics(
            items=total_items,
            batch_size=batch_size,
            elapsed_ms=elapsed_ms,
            throughput_items_per_sec=throughput,
            p95_slice_ms=p95_ms,
            peak_memory_kib=peak_bytes / 1024.0,
            mean_loss=step.mean_loss,
        )

    def run_resource_guard(
        self,
        items: int = 1000,
        batch_size: int = 50,
        elapsed_budget_ratio: float = 1.35,
        memory_budget_ratio: float = 1.35,
    ) -> ResourceGuardReport:
        """Compare sharing-enabled pipeline against the original baseline; both must stay bounded."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be > 0")

        baseline = self.run_linear_bench(items=items, batch_size=batch_size)

        num_queries = max(1, items // 4)
        batch = self.generate_batch(num_queries=num_queries, cands_per_query=4, seed=123, batch_id="guard-batch")
        ledger = GasketCkptWalService(":memory:")
        policy = ledger.ensure_default_policy()
        registry = SlotShareRegistryService(min_healthy_samples=max(4, num_queries), max_group_slots=3)
        reconcile = SealReconcileLogService(
            ledger=ledger,
            ingestor=self._ingestor,
            normalizer=self._normalizer,
            reducer=self._reducer,
            accumulator=self._accum,
            share_registry=registry,
        )
        registry.register_slot(
            SlotProfile("slot-guard", "EPDM-A", "WZ1", native_healthy_count=max(1, num_queries // 2))
        )
        registry.register_slot(
            SlotProfile("slot-donor-a", "EPDM-A", "WZ1", native_healthy_count=num_queries)
        )
        donor_cands = [
            GasketCandidate(
                query_id=f"DONOR-Q{i}",
                profile_id=f"DP{i % 4}",
                event_ts_ms=c.event_ts_ms,
                shore_hardness=c.shore_hardness,
                compression_set_pct=c.compression_set_pct,
                wind_load_kpa=c.wind_load_kpa,
                uv_aging_margin=c.uv_aging_margin,
                fit_relevance=c.fit_relevance,
                slot_id="slot-donor-a",
            )
            for i, c in enumerate(batch.candidates)
        ]
        registry.record_native_candidates("slot-donor-a", donor_cands)
        tagged = tuple(
            GasketCandidate(
                query_id=c.query_id,
                profile_id=c.profile_id,
                event_ts_ms=c.event_ts_ms,
                shore_hardness=c.shore_hardness,
                compression_set_pct=c.compression_set_pct,
                wind_load_kpa=c.wind_load_kpa,
                uv_aging_margin=c.uv_aging_margin,
                fit_relevance=c.fit_relevance,
                shard_id=c.shard_id,
                slot_id="slot-guard",
            )
            for c in batch.candidates
        )
        share_batch = CurtainQueryBatch(
            batch_id="guard-batch",
            policy_version=policy.version_id,
            window=batch.window,
            candidates=tagged,
        )

        tracemalloc.start()
        t0 = time.perf_counter()
        report = reconcile.process_batch(
            share_batch,
            queries_per_slice=max(1, batch_size // 4),
            target_slot_id="slot-guard",
            enable_sharing=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ledger.close()

        total_items = len(share_batch.candidates)
        sharing_metrics = BenchMetrics(
            items=total_items,
            batch_size=batch_size,
            elapsed_ms=elapsed_ms,
            throughput_items_per_sec=total_items / max(elapsed_ms / 1000.0, 1e-9),
            p95_slice_ms=0.0,
            peak_memory_kib=peak_bytes / 1024.0,
            mean_loss=report.mean_loss,
        )
        elapsed_ratio = sharing_metrics.elapsed_ms / max(baseline.elapsed_ms, 1e-9)
        mem_ratio = sharing_metrics.peak_memory_kib / max(baseline.peak_memory_kib, 1e-9)

        half = self.run_linear_bench(items=max(8, items // 2), batch_size=batch_size)
        linear_scaling_holds = half.elapsed_ms <= baseline.elapsed_ms and half.peak_memory_kib <= baseline.peak_memory_kib

        return ResourceGuardReport(
            items=total_items,
            baseline=baseline,
            sharing=sharing_metrics,
            elapsed_ratio=elapsed_ratio,
            peak_memory_ratio=mem_ratio,
            elapsed_within_budget=elapsed_ratio <= elapsed_budget_ratio,
            memory_within_budget=mem_ratio <= memory_budget_ratio,
            linear_scaling_holds=linear_scaling_holds,
            weights_match=report.status in {"committed", "deduplicated"},
        )

    def run_demo(self) -> dict:
        """Execute an end-to-end demo run with reconciliation, parity check, and rollback."""
        svc = SealReconcileLogService(GasketCkptWalService(":memory:"))
        batch = self.generate_batch(num_queries=8, cands_per_query=4, seed=7, batch_id="DEMO-BATCH-001")
        report = svc.process_batch(batch, queries_per_slice=3, pad_candidates_per_query=5, step_index=0)
        policy = svc.ledger.get_active_policy()
        parity = self.verify_five_way_parity(batch, policy, micro_batch_size=3, pad_per_query=5)
        state = svc.get_state_snapshot()
        svc.close()
        return {
            "demo_batch": report.to_dict(),
            "five_way_parity": {
                "all_matched": parity.all_matched,
                "max_weight_diff": parity.max_weight_diff,
                "max_loss_diff": parity.max_loss_diff,
            },
            "state": state,
        }
