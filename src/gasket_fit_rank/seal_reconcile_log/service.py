"""End-to-end reconciliation, pipeline orchestration, and WAL audit logging."""

from __future__ import annotations

from typing import Any

from gasket_fit_rank.curtain_req_in import CurtainQueryBatch, CurtainReqInService
from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService, RollbackResult, RetractionRecord
from gasket_fit_rank.gasket_ckpt_wal.service import compute_payload_digest
from gasket_fit_rank.profile_tree_red import ProfileTreeRedService
from gasket_fit_rank.seal_reconcile_log.contracts import (
    AuditSummary,
    ConservationCheck,
    PipelineRunReport,
)
from gasket_fit_rank.seal_weight_accum import SealWeightAccumService
from gasket_fit_rank.shore_pad_filter import ShorePadFilterService
from gasket_fit_rank.slot_share_registry import SlotShareRegistryService
from gasket_fit_rank.weather_drift_gate import WeatherDriftGateService


class SealReconcileLogService:
    """Orchestrates curtain-wall gasket batches, verifies conservation, and writes audit logs."""

    def __init__(
        self,
        ledger: GasketCkptWalService | None = None,
        ingestor: CurtainReqInService | None = None,
        normalizer: ShorePadFilterService | None = None,
        reducer: ProfileTreeRedService | None = None,
        accumulator: SealWeightAccumService | None = None,
        drift_gate: WeatherDriftGateService | None = None,
        share_registry: SlotShareRegistryService | None = None,
    ) -> None:
        self.ledger = ledger or GasketCkptWalService(":memory:")
        self.ledger.ensure_default_policy()
        self.ingestor = ingestor or CurtainReqInService()
        self.normalizer = normalizer or ShorePadFilterService()
        self.reducer = reducer or ProfileTreeRedService()
        self.accumulator = accumulator or SealWeightAccumService(self.reducer)
        self.drift_gate = drift_gate or WeatherDriftGateService()
        self.share_registry = share_registry

    def close(self) -> None:
        """Close backing WAL ledger connection."""
        self.ledger.close()

    def _batch_digest(
        self,
        batch: CurtainQueryBatch,
        queries_per_slice: int,
        pad_per_query: int,
        borrowed: tuple = (),
    ) -> str:
        payload = {
            "batch_id": batch.batch_id,
            "policy_version": batch.policy_version,
            "window": [batch.window.window_start_ms, batch.window.window_end_ms, batch.window.late_grace_ms],
            "queries_per_slice": queries_per_slice,
            "pad_per_query": pad_per_query,
            "candidates": [
                [
                    c.query_id,
                    c.profile_id,
                    c.event_ts_ms,
                    c.shore_hardness,
                    c.compression_set_pct,
                    c.wind_load_kpa,
                    c.uv_aging_margin,
                    c.fit_relevance,
                    c.is_padding,
                    getattr(c, "slot_id", ""),
                    getattr(c, "origin_slot_id", ""),
                    bool(getattr(c, "is_borrowed", False)),
                ]
                for c in batch.candidates
            ],
            "borrowed": [
                [c.query_id, c.profile_id, c.origin_slot_id]
                for c in borrowed
            ],
        }
        return compute_payload_digest(payload)

    def verify_conservation(
        self,
        total_received: int,
        window_rejected: int,
        accepted_non_pad: int,
        explicit_padding_in: int,
        sentinel_isolated: int,
        valid_after_filter: int,
        quarantined_spikes: int,
        preserved_tail: int,
    ) -> ConservationCheck:
        """Check strict sample conservation across ingestion and filtering stages."""
        ingest_ok = total_received == (accepted_non_pad + window_rejected + explicit_padding_in)
        filter_ok = accepted_non_pad == (valid_after_filter + sentinel_isolated)
        return ConservationCheck(
            total_received=total_received,
            window_rejected=window_rejected,
            padding_received=explicit_padding_in,
            sentinel_isolated=sentinel_isolated,
            valid_after_filter=valid_after_filter,
            quarantined_spikes=quarantined_spikes,
            preserved_tail=preserved_tail,
            conserved=ingest_ok and filter_ok,
        )

    def process_batch(
        self,
        batch: CurtainQueryBatch,
        queries_per_slice: int = 4,
        pad_candidates_per_query: int = 0,
        expected_revision: int | None = None,
        step_index: int = 0,
        target_slot_id: str | None = None,
        enable_sharing: bool = False,
    ) -> PipelineRunReport:
        """Run full pipeline on a CurtainQueryBatch and record reconciliation results."""
        if enable_sharing and self.share_registry is not None:
            effective_slot = target_slot_id or self._infer_target_slot(batch)
            if effective_slot:
                return self.share_registry.run_batch_once(
                    f"{batch.batch_id}:{effective_slot}",
                    lambda: self._process_batch_inner(
                        batch,
                        queries_per_slice,
                        pad_candidates_per_query,
                        expected_revision,
                        step_index,
                        effective_slot,
                        True,
                    ),
                )
        return self._process_batch_inner(
            batch,
            queries_per_slice,
            pad_candidates_per_query,
            expected_revision,
            step_index,
            target_slot_id,
            False,
        )

    @staticmethod
    def _infer_target_slot(batch: CurtainQueryBatch) -> str:
        slots = {getattr(c, "slot_id", "") for c in batch.candidates if getattr(c, "slot_id", "")}
        return next(iter(slots)) if len(slots) == 1 else ""

    def _process_batch_inner(
        self,
        batch: CurtainQueryBatch,
        queries_per_slice: int,
        pad_candidates_per_query: int,
        expected_revision: int | None,
        step_index: int,
        target_slot_id: str | None,
        enable_sharing: bool,
    ) -> PipelineRunReport:
        """Internal deterministic pipeline; sharing adjudication and borrowing happen up front."""
        active_policy = self.ledger.assert_policy_current(batch.policy_version, expected_revision=expected_revision)

        share_group_id = ""
        borrowed: tuple = ()
        share_decision = None
        effective_batch = batch
        if enable_sharing and self.share_registry is not None and target_slot_id:
            accepted_pre, _ = self.ingestor.admit_candidates(batch.candidates, batch.window)
            native_pre = [c for c in accepted_pre if not c.is_padding and not getattr(c, "is_borrowed", False)]
            self.share_registry.record_native_candidates(target_slot_id, native_pre)
            share_decision = self.share_registry.adjudicate_sharing(target_slot_id)
            if share_decision.approved:
                borrowed = self.share_registry.borrow_candidates(target_slot_id, share_decision)
                share_group_id = share_decision.group_id
                effective_batch = CurtainQueryBatch(
                    batch_id=batch.batch_id,
                    policy_version=batch.policy_version,
                    window=batch.window,
                    candidates=tuple(batch.candidates) + borrowed,
                    shard_id=batch.shard_id,
                )

        digest = self._batch_digest(effective_batch, queries_per_slice, pad_candidates_per_query, borrowed)

        existing = self.ledger.get_batch_record(effective_batch.batch_id)
        if existing is not None:
            commit_res = self.ledger.commit_batch_checkpoint(
                batch_id=effective_batch.batch_id,
                policy_version=effective_batch.policy_version,
                expected_revision=active_policy.revision,
                payload_digest=digest,
                valid_queries=existing.valid_queries,
                quarantined_count=existing.quarantined_count,
                step_index=step_index,
                new_weights=active_policy.weights,
                mean_loss=0.0,
            )
            cons = self.verify_conservation(
                len(effective_batch.candidates), 0, 0, 0, 0, 0, existing.quarantined_count, 0
            )
            return PipelineRunReport(
                batch_id=effective_batch.batch_id,
                status="deduplicated",
                deduplicated=True,
                policy_version=commit_res.policy_version,
                policy_revision=commit_res.policy_revision,
                checkpoint_id=commit_res.checkpoint_id,
                active_queries=existing.valid_queries,
                skipped_padding_slices=0,
                mean_loss=0.0,
                prev_weights=commit_res.weights,
                new_weights=commit_res.weights,
                gate_decision="deduplicated",
                conservation=cons,
                reasons=("idempotent_replay",),
                share_group_id=share_group_id,
                target_slot_id=target_slot_id or "",
                borrowed_count=len(borrowed),
            )

        ingest_res = self.ingestor.slice_into_micro_batches(
            effective_batch,
            queries_per_slice=queries_per_slice,
            pad_candidates_per_query=pad_candidates_per_query,
        )
        explicit_pad_in = sum(1 for c in effective_batch.candidates if c.is_padding)
        filtered = self.normalizer.normalize_slices(ingest_res.slices, active_policy)

        reductions = [self.reducer.reduce_slice(sl, active_policy) for sl in filtered.slices]
        update_step = self.accumulator.apply_batch_reductions(reductions, active_policy, step_index=step_index)
        verdict = self.drift_gate.evaluate_gate(filtered, update_step, active_policy)

        cons = self.verify_conservation(
            total_received=ingest_res.total_received,
            window_rejected=len(ingest_res.rejected),
            accepted_non_pad=ingest_res.accepted_count,
            explicit_padding_in=explicit_pad_in,
            sentinel_isolated=len(filtered.isolated),
            valid_after_filter=filtered.valid_candidates,
            quarantined_spikes=verdict.metrics.quarantined_spikes,
            preserved_tail=verdict.metrics.preserved_tail_count,
        )

        checkpoint_id = ""
        final_rev = active_policy.revision
        final_weights = active_policy.weights
        status = verdict.decision

        if verdict.allow_commit and update_step.active_queries > 0:
            commit_res = self.ledger.commit_batch_checkpoint(
                batch_id=effective_batch.batch_id,
                policy_version=active_policy.version_id,
                expected_revision=active_policy.revision,
                payload_digest=digest,
                valid_queries=update_step.active_queries,
                quarantined_count=verdict.metrics.quarantined_spikes,
                step_index=step_index,
                new_weights=update_step.new_weights,
                mean_loss=update_step.mean_loss,
            )
            checkpoint_id = commit_res.checkpoint_id
            final_rev = commit_res.policy_revision
            final_weights = commit_res.weights
            status = commit_res.status
            if self.share_registry is not None:
                self.share_registry.refresh_alerts_for_revision(final_rev)
                if target_slot_id and verdict.borrowed_quarantined_profiles and share_decision is not None:
                    for donor_id in share_decision.donor_slot_ids:
                        self.share_registry.raise_alert(
                            donor_id,
                            reason="borrowed_ozone_brittleness",
                            severity="warning",
                            created_revision=final_rev,
                        )

        report = PipelineRunReport(
            batch_id=effective_batch.batch_id,
            status=status,
            deduplicated=False,
            policy_version=active_policy.version_id,
            policy_revision=final_rev,
            checkpoint_id=checkpoint_id,
            active_queries=update_step.active_queries,
            skipped_padding_slices=update_step.skipped_padding_slices,
            mean_loss=update_step.mean_loss,
            prev_weights=update_step.prev_weights,
            new_weights=final_weights,
            gate_decision=verdict.decision,
            conservation=cons,
            reasons=verdict.reasons,
            share_group_id=share_group_id,
            target_slot_id=target_slot_id or "",
            borrowed_count=len(borrowed),
            constant_channels=filtered.stats.constant_channels,
        )
        self.ledger.append_audit_entry(
            entry_id=f"aud-{effective_batch.batch_id}-r{final_rev}",
            batch_id=effective_batch.batch_id,
            policy_version=active_policy.version_id,
            status=status,
            summary=report.to_dict(),
        )
        return report

    def rollback_policy(self, target_version: str, expected_revision: int | None = None) -> RollbackResult:
        """Roll back active policy version and append a rollback audit entry."""
        res = self.ledger.rollback_policy(target_version, expected_revision=expected_revision)
        self.ledger.append_audit_entry(
            entry_id=f"aud-rollback-{target_version}-r{res.new_revision}",
            batch_id="POLICY_ROLLBACK",
            policy_version=target_version,
            status="rolled_back",
            summary={
                "target_version": res.target_version,
                "new_revision": res.new_revision,
                "frozen_batches": res.frozen_batches,
                "frozen_checkpoints": res.frozen_checkpoints,
            },
        )
        return res

    def retract_batch(self, batch_id: str, reason: str = "late_correction") -> RetractionRecord:
        """Retract a batch and log cascade-frozen checkpoints."""
        rec = self.ledger.retract_batch(batch_id, reason=reason)
        active = self.ledger.get_active_policy()
        self.ledger.append_audit_entry(
            entry_id=f"aud-retract-{rec.retraction_id}",
            batch_id=batch_id,
            policy_version=active.version_id,
            status="retracted",
            summary={
                "retraction_id": rec.retraction_id,
                "reason": rec.reason,
                "frozen_checkpoints": rec.frozen_checkpoints,
            },
        )
        return rec

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return current active policy, weights, and checkpoint freeze counters."""
        active = self.ledger.get_active_policy()
        ckpts = self.ledger.list_checkpoints(include_frozen=True)
        frozen_cnt = sum(1 for c in ckpts if c.frozen)
        return {
            "active_version": active.version_id,
            "revision": active.revision,
            "frozen": active.frozen,
            "weights": list(active.weights),
            "learning_rate": active.learning_rate,
            "total_checkpoints": len(ckpts),
            "frozen_checkpoints": frozen_cnt,
        }

    def get_audit_summary(self, limit: int = 50) -> AuditSummary:
        """Return aggregated ledger state and recent audit journal rows."""
        active = self.ledger.get_active_policy()
        ckpts = self.ledger.list_checkpoints(include_frozen=True)
        entries = self.ledger.list_audit_entries(limit=limit)
        return AuditSummary(
            active_version=active.version_id,
            active_revision=active.revision,
            active_weights=active.weights,
            total_checkpoints=len(ckpts),
            frozen_checkpoints=sum(1 for c in ckpts if c.frozen),
            entries=tuple(entries),
        )
