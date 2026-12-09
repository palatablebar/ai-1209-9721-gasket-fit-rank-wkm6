"""Ozone/UV aging drift quarantine, high-wind tail preservation, and commit gating."""

from __future__ import annotations

import math
from typing import Sequence

from gasket_fit_rank.gasket_ckpt_wal.contracts import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.seal_weight_accum.contracts import WeightUpdateStep
from gasket_fit_rank.shore_pad_filter.contracts import FilteredBatch, NormalizedCandidate
from gasket_fit_rank.weather_drift_gate.contracts import DriftMetrics, GateThresholds, GateVerdict


class WeatherDriftGateService:
    """Evaluates aging drift anomalies while preserving high-wind coastal EPDM tail profiles."""

    def __init__(self, thresholds: GateThresholds | None = None) -> None:
        self._thresholds = thresholds or GateThresholds()

    def _is_coastal_high_wind_tail(self, cand: NormalizedCandidate) -> bool:
        shore, comp_set, wind_kpa, uv_margin = cand.raw_features
        return (
            shore >= self._thresholds.shore_tail_min
            and wind_kpa >= self._thresholds.wind_tail_min_kpa
            and comp_set <= self._thresholds.max_compression_set_pct
            and uv_margin >= self._thresholds.min_uv_margin
        )

    def _is_aging_spike(self, cand: NormalizedCandidate) -> bool:
        _, comp_set, _, uv_margin = cand.raw_features
        if comp_set > self._thresholds.max_compression_set_pct or uv_margin < self._thresholds.min_uv_margin:
            return True
        max_abs_z = max(abs(z) for z in cand.norm_features)
        return max_abs_z > self._thresholds.drift_z_threshold and not self._is_coastal_high_wind_tail(cand)

    def inspect_candidates(
        self,
        candidates: Sequence[NormalizedCandidate],
    ) -> tuple[list[str], list[str], float, float, int]:
        """Classify valid candidates into aging spikes vs preserved high-wind tail profiles."""
        quarantined: list[str] = []
        preserved_tail: list[str] = []
        comp_sum = 0.0
        uv_sum = 0.0
        valid_n = 0

        for cand in candidates:
            if cand.is_padding or cand.mask <= 0.0:
                continue
            valid_n += 1
            comp_sum += cand.raw_features[1]
            uv_sum += cand.raw_features[3]
            if self._is_aging_spike(cand):
                quarantined.append(f"{cand.query_id}:{cand.profile_id}")
            elif self._is_coastal_high_wind_tail(cand):
                preserved_tail.append(f"{cand.query_id}:{cand.profile_id}")

        mean_comp = comp_sum / valid_n if valid_n > 0 else 0.0
        mean_uv = uv_sum / valid_n if valid_n > 0 else 0.0
        return quarantined, preserved_tail, mean_comp, mean_uv, valid_n

    def evaluate_gate(
        self,
        filtered_batch: FilteredBatch,
        update_step: WeightUpdateStep,
        active_policy: GasketPolicyRecord,
        cross_batch_max_drift: float = 0.0,
    ) -> GateVerdict:
        """Decide whether a ranking weight update can commit or must be blocked/quarantined."""
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen; commit rejected")
        if filtered_batch.policy_version != active_policy.version_id or update_step.policy_version != active_policy.version_id:
            raise StalePolicyError(
                f"stale policy mismatch at drift gate: batch={filtered_batch.policy_version}, "
                f"step={update_step.policy_version}, active={active_policy.version_id}"
            )

        all_cands = [c for sl in filtered_batch.slices for c in sl.candidates]
        quarantined, preserved_tail, mean_comp, mean_uv, valid_n = self.inspect_candidates(all_cands)

        delta_sq = sum(
            (update_step.new_weights[i] - update_step.prev_weights[i]) ** 2 for i in range(4)
        )
        weight_delta_l2 = math.sqrt(delta_sq)
        quarantine_ratio = len(quarantined) / valid_n if valid_n > 0 else 0.0
        tail_downweight = 0.75 if preserved_tail else 1.0

        reasons: list[str] = []
        allow_commit = True
        decision = "commit"

        if valid_n == 0 or update_step.active_queries == 0:
            allow_commit = True
            decision = "noop_all_padding"
            reasons.append("no_active_queries_to_update")
        else:
            if quarantine_ratio > self._thresholds.max_quarantine_ratio:
                allow_commit = False
                decision = "quarantine_block"
                reasons.append("excessive_weather_aging_spikes")
            if weight_delta_l2 > self._thresholds.max_weight_delta_l2:
                allow_commit = False
                decision = "quarantine_block"
                reasons.append("weight_delta_exceeds_guardrail")
            if cross_batch_max_drift > 1e-6:
                allow_commit = False
                decision = "parity_mismatch_block"
                reasons.append("cross_batch_parity_drift")
            if allow_commit and preserved_tail:
                decision = "commit_with_tail_downweight"
                reasons.append("high_wind_shore_tail_preserved")

        metrics = DriftMetrics(
            valid_count=valid_n,
            quarantined_spikes=len(quarantined),
            preserved_tail_count=len(preserved_tail),
            quarantine_ratio=quarantine_ratio,
            weight_delta_l2=weight_delta_l2,
            mean_compression_set=mean_comp,
            mean_uv_margin=mean_uv,
            tail_downweight_factor=tail_downweight,
        )
        return GateVerdict(
            allow_commit=allow_commit,
            decision=decision,
            policy_version=active_policy.version_id,
            policy_revision=active_policy.revision,
            metrics=metrics,
            quarantined_profiles=tuple(quarantined),
            preserved_tail_profiles=tuple(preserved_tail),
            reasons=tuple(reasons),
        )
