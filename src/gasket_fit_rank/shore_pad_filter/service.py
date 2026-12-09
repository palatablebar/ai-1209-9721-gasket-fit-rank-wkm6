"""Feature sanitization, anchor-shifted normalization, and padding zero-masking."""

from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Iterable, Sequence

from gasket_fit_rank.curtain_req_in.contracts import GasketCandidate, MicroBatchSlice
from gasket_fit_rank.gasket_ckpt_wal.contracts import GasketPolicyRecord, StalePolicyError
from gasket_fit_rank.shore_pad_filter.contracts import (
    ChannelStats,
    FilteredBatch,
    FilteredSlice,
    NormalizedCandidate,
    SentinelIsolation,
    ShardMomentSummary,
)

SENTINEL_VALUES = (-9999.0, -999.0, -99999.0, -1e9, 1e9)
DEFAULT_ANCHORS = ("0", "0", "0", "0")


class ShorePadFilterService:
    """Cleans sentinels, isolates non-finite entries, and masks padding candidates."""

    def __init__(self, allow_large_offset_channels: bool = True) -> None:
        self._allow_large_offset_channels = allow_large_offset_channels

    def check_candidate_health(self, cand: GasketCandidate) -> str | None:
        """Return isolation reason string if candidate holds non-finite or sentinel values."""
        feats = cand.feature_tuple()
        for val in feats:
            if not math.isfinite(val):
                return "non_finite_feature"
            for sent in SENTINEL_VALUES:
                if abs(val - sent) <= 1e-6:
                    return "sentinel_value"
        if not math.isfinite(cand.fit_relevance) or cand.fit_relevance < 0.0:
            return "invalid_relevance"
        if not self._allow_large_offset_channels:
            if cand.shore_hardness < 10.0 or cand.shore_hardness > 100.0:
                return "shore_hardness_out_of_bounds"
        elif cand.shore_hardness < 0.0 or cand.compression_set_pct < 0.0 or cand.wind_load_kpa < 0.0 or cand.uv_aging_margin < 0.0:
            return "negative_physical_feature"
        return None

    def _verify_policy(self, slice_policy_version: str, active_policy: GasketPolicyRecord) -> None:
        if active_policy.frozen:
            raise StalePolicyError(f"policy {active_policy.version_id} is frozen")
        if slice_policy_version != active_policy.version_id:
            raise StalePolicyError(
                f"batch policy {slice_policy_version} does not match active {active_policy.version_id}"
            )

    def summarize_shard_moments(
        self,
        candidates: Sequence[GasketCandidate],
        shard_id: str = "shard-0",
    ) -> ShardMomentSummary:
        """Compute anchor-shifted decimal sums and squared deviations for valid candidates."""
        valid = sorted(
            (c for c in candidates if not c.is_padding and self.check_candidate_health(c) is None),
            key=lambda c: (c.query_id, c.profile_id),
        )
        if not valid:
            return ShardMomentSummary(
                shard_id=shard_id,
                valid_count=0,
                anchors=DEFAULT_ANCHORS,
                shifted_sums=("0", "0", "0", "0"),
                shifted_sq_sums=("0", "0", "0", "0"),
            )

        with localcontext() as ctx:
            ctx.prec = 50
            anchors = [Decimal(repr(v)) for v in valid[0].feature_tuple()]
            sums = [Decimal(0)] * 4
            sq_sums = [Decimal(0)] * 4
            for cand in valid:
                vals = cand.feature_tuple()
                for idx in range(4):
                    diff = Decimal(repr(vals[idx])) - anchors[idx]
                    sums[idx] += diff
                    sq_sums[idx] += diff * diff
            return ShardMomentSummary(
                shard_id=shard_id,
                valid_count=len(valid),
                anchors=tuple(str(a) for a in anchors),  # type: ignore[arg-type]
                shifted_sums=tuple(str(s) for s in sums),  # type: ignore[arg-type]
                shifted_sq_sums=tuple(str(sq) for sq in sq_sums),  # type: ignore[arg-type]
            )

    def merge_channel_stats(
        self,
        summaries: Iterable[ShardMomentSummary],
        min_scale_floor: float = 1e-6,
    ) -> ChannelStats:
        """Combine anchor-shifted shard moment summaries into invariant channel statistics."""
        non_empty = [s for s in summaries if s.valid_count > 0]
        if not non_empty:
            return ChannelStats(
                means=(0.0, 0.0, 0.0, 0.0),
                stds=(1.0, 1.0, 1.0, 1.0),
                valid_count=0,
                min_scale_floor=min_scale_floor,
            )

        floor_dec = Decimal(repr(max(min_scale_floor, 1e-12)))
        with localcontext() as ctx:
            ctx.prec = 50
            base_anchors = [Decimal(a) for a in non_empty[0].anchors]
            total_n = 0
            total_shifted_sum = [Decimal(0)] * 4
            total_shifted_sq = [Decimal(0)] * 4

            for summary in non_empty:
                n = Decimal(summary.valid_count)
                total_n += summary.valid_count
                for idx in range(4):
                    anchor_i = Decimal(summary.anchors[idx])
                    shift_delta = anchor_i - base_anchors[idx]
                    sum_i = Decimal(summary.shifted_sums[idx])
                    sq_i = Decimal(summary.shifted_sq_sums[idx])
                    # Re-anchor sum((x - a_i)^2) around base_anchor a_0 cleanly
                    total_shifted_sum[idx] += sum_i + n * shift_delta
                    total_shifted_sq[idx] += sq_i + Decimal(2) * shift_delta * sum_i + n * shift_delta * shift_delta

            means: list[float] = []
            stds: list[float] = []
            constant_flags: list[bool] = []
            n_dec = Decimal(total_n)
            for idx in range(4):
                mean_shifted = total_shifted_sum[idx] / n_dec
                mean_abs = base_anchors[idx] + mean_shifted
                var = (total_shifted_sq[idx] / n_dec) - (mean_shifted * mean_shifted)
                if var < Decimal(0):
                    var = Decimal(0)
                raw_std = var.sqrt()
                constant_flags.append(raw_std < floor_dec)
                std = floor_dec if raw_std < floor_dec else raw_std
                means.append(float(mean_abs))
                stds.append(float(std))
            return ChannelStats(
                means=(means[0], means[1], means[2], means[3]),
                stds=(stds[0], stds[1], stds[2], stds[3]),
                valid_count=total_n,
                min_scale_floor=min_scale_floor,
                constant_channels=(
                    constant_flags[0],
                    constant_flags[1],
                    constant_flags[2],
                    constant_flags[3],
                ),
            )

    def normalize_slices(
        self,
        slices: Sequence[MicroBatchSlice],
        active_policy: GasketPolicyRecord,
        reference_stats: ChannelStats | None = None,
    ) -> FilteredBatch:
        """Filter sentinels, mask padding slots to zero, and normalize valid candidates."""
        if not slices:
            stats = reference_stats or ChannelStats((0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), 0, active_policy.min_scale_floor)
            return FilteredBatch(
                batch_id="",
                policy_version=active_policy.version_id,
                policy_revision=active_policy.revision,
                stats=stats,
                slices=(),
            )

        batch_id = slices[0].batch_id
        for sl in slices:
            self._verify_policy(sl.policy_version, active_policy)

        isolated: list[SentinelIsolation] = []
        valid_pool: list[GasketCandidate] = []
        slice_filtered_items: list[list[tuple[GasketCandidate, bool]]] = []

        for sl in slices:
            kept: list[tuple[GasketCandidate, bool]] = []
            for cand in sl.candidates:
                if cand.is_padding:
                    kept.append((cand, True))
                    continue
                reason = self.check_candidate_health(cand)
                if reason is not None:
                    isolated.append(
                        SentinelIsolation(
                            query_id=cand.query_id,
                            profile_id=cand.profile_id,
                            reason=reason,
                            raw_features=cand.feature_tuple(),
                        )
                    )
                    continue
                valid_pool.append(cand)
                kept.append((cand, False))
            slice_filtered_items.append(kept)

        if reference_stats is not None:
            stats = reference_stats
        else:
            summary = self.summarize_shard_moments(valid_pool, shard_id="batch")
            stats = self.merge_channel_stats([summary], min_scale_floor=active_policy.min_scale_floor)

        out_slices: list[FilteredSlice] = []
        total_valid = 0
        total_pad = 0
        for sl, kept in zip(slices, slice_filtered_items):
            norm_cands: list[NormalizedCandidate] = []
            sl_valid = 0
            sl_pad = 0
            for cand, is_pad in kept:
                if is_pad:
                    sl_pad += 1
                    total_pad += 1
                    norm_cands.append(
                        NormalizedCandidate(
                            query_id=cand.query_id,
                            profile_id=cand.profile_id,
                            shard_id=cand.shard_id,
                            raw_features=(0.0, 0.0, 0.0, 0.0),
                            norm_features=(0.0, 0.0, 0.0, 0.0),
                            fit_relevance=0.0,
                            mask=0.0,
                            is_padding=True,
                            slot_id=getattr(cand, "slot_id", "") or "",
                            origin_slot_id=getattr(cand, "origin_slot_id", "") or "",
                            is_borrowed=False,
                        )
                    )
                else:
                    sl_valid += 1
                    total_valid += 1
                    raw = cand.feature_tuple()
                    with localcontext() as ctx:
                        ctx.prec = 50
                        norm = tuple(
                            float((Decimal(repr(raw[i])) - Decimal(repr(stats.means[i]))) / Decimal(repr(stats.stds[i])))
                            for i in range(4)
                        )
                    norm_cands.append(
                        NormalizedCandidate(
                            query_id=cand.query_id,
                            profile_id=cand.profile_id,
                            shard_id=cand.shard_id,
                            raw_features=raw,
                            norm_features=(norm[0], norm[1], norm[2], norm[3]),
                            fit_relevance=float(cand.fit_relevance),
                            mask=1.0,
                            is_padding=False,
                            slot_id=getattr(cand, "slot_id", "") or "",
                            origin_slot_id=getattr(cand, "origin_slot_id", "") or "",
                            is_borrowed=bool(getattr(cand, "is_borrowed", False)),
                        )
                    )
            out_slices.append(
                FilteredSlice(
                    batch_id=sl.batch_id,
                    slice_index=sl.slice_index,
                    policy_version=active_policy.version_id,
                    policy_revision=active_policy.revision,
                    candidates=tuple(norm_cands),
                    valid_count=sl_valid,
                    padding_count=sl_pad,
                )
            )

        return FilteredBatch(
            batch_id=batch_id,
            policy_version=active_policy.version_id,
            policy_revision=active_policy.revision,
            stats=stats,
            slices=tuple(out_slices),
            isolated=tuple(isolated),
            valid_candidates=total_valid,
            padding_candidates=total_pad,
        )
