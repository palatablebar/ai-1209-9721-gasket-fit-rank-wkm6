"""Curtain-wall EPDM gasket profile ingestion, window gating, and micro-batch slicing."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from gasket_fit_rank.curtain_req_in.contracts import (
    CurtainQueryBatch,
    GasketCandidate,
    IngestResult,
    MicroBatchSlice,
    WindowRejection,
    WindowSpec,
)


def make_padding_candidate(query_id: str, slot_index: int, window_end_ms: int, shard_id: str) -> GasketCandidate:
    """Construct a zero-weight padding slot candidate for fixed-width micro-batches."""
    return GasketCandidate(
        query_id=query_id,
        profile_id=f"__PAD_{slot_index:04d}__",
        event_ts_ms=window_end_ms,
        shore_hardness=0.0,
        compression_set_pct=0.0,
        wind_load_kpa=0.0,
        uv_aging_margin=0.0,
        fit_relevance=0.0,
        shard_id=shard_id,
        is_padding=True,
    )


class CurtainReqInService:
    """Validates window admission and slices query groups into padded micro-batches."""

    def __init__(self, default_late_grace_ms: int = 15000) -> None:
        if default_late_grace_ms < 0:
            raise ValueError("default_late_grace_ms must be >= 0")
        self._default_late_grace_ms = default_late_grace_ms

    def parse_raw_batch(self, payload: dict) -> CurtainQueryBatch:
        """Parse an untrusted JSON-compatible dictionary into a CurtainQueryBatch."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        policy_version = str(payload.get("policy_version", "")).strip()
        if not policy_version:
            raise ValueError("policy_version is required")
        win_raw = payload.get("window") or {}
        window = WindowSpec(
            window_start_ms=int(win_raw.get("window_start_ms", 0)),
            window_end_ms=int(win_raw.get("window_end_ms", 0)),
            late_grace_ms=int(win_raw.get("late_grace_ms", self._default_late_grace_ms)),
        )
        shard_id = str(payload.get("shard_id", "shard-0")).strip() or "shard-0"
        raw_items = payload.get("candidates")
        if not isinstance(raw_items, list):
            raise ValueError("candidates must be a list")
        candidates: list[GasketCandidate] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                raise ValueError(f"candidate at index {idx} must be an object")
            q_id = str(item.get("query_id", "")).strip()
            p_id = str(item.get("profile_id", "")).strip()
            if not q_id or not p_id:
                raise ValueError(f"candidate at index {idx} requires query_id and profile_id")
            slot_id = str(item.get("slot_id", "")).strip()
            origin_slot_id = str(item.get("origin_slot_id", "")).strip()
            candidates.append(
                GasketCandidate(
                    query_id=q_id,
                    profile_id=p_id,
                    event_ts_ms=int(item.get("event_ts_ms", window.window_end_ms)),
                    shore_hardness=float(item.get("shore_hardness", 0.0)),
                    compression_set_pct=float(item.get("compression_set_pct", 0.0)),
                    wind_load_kpa=float(item.get("wind_load_kpa", 0.0)),
                    uv_aging_margin=float(item.get("uv_aging_margin", 0.0)),
                    fit_relevance=float(item.get("fit_relevance", 0.0)),
                    shard_id=str(item.get("shard_id", shard_id)).strip() or shard_id,
                    is_padding=bool(item.get("is_padding", False)),
                    slot_id=slot_id,
                    origin_slot_id=origin_slot_id,
                    is_borrowed=bool(item.get("is_borrowed", False)),
                )
            )
        return CurtainQueryBatch(
            batch_id=batch_id,
            policy_version=policy_version,
            window=window,
            candidates=tuple(candidates),
            shard_id=shard_id,
        )

    def admit_candidates(
        self,
        candidates: Sequence[GasketCandidate],
        window: WindowSpec,
    ) -> tuple[list[GasketCandidate], list[WindowRejection]]:
        """Enforce strict window bounds, separating future leaks and expired late items."""
        accepted: list[GasketCandidate] = []
        rejected: list[WindowRejection] = []
        min_allowed_ts = window.window_start_ms - window.late_grace_ms
        for cand in candidates:
            if cand.is_padding:
                accepted.append(cand)
                continue
            if cand.event_ts_ms > window.window_end_ms:
                rejected.append(
                    WindowRejection(
                        query_id=cand.query_id,
                        profile_id=cand.profile_id,
                        event_ts_ms=cand.event_ts_ms,
                        reason="future_window_leak",
                    )
                )
                continue
            if cand.event_ts_ms < min_allowed_ts:
                rejected.append(
                    WindowRejection(
                        query_id=cand.query_id,
                        profile_id=cand.profile_id,
                        event_ts_ms=cand.event_ts_ms,
                        reason="expired_late_arrival",
                    )
                )
                continue
            accepted.append(cand)
        return accepted, rejected

    def slice_into_micro_batches(
        self,
        batch: CurtainQueryBatch,
        queries_per_slice: int = 4,
        pad_candidates_per_query: int = 0,
    ) -> IngestResult:
        """Admit candidates by time window and slice queries into padded micro-batches."""
        if queries_per_slice <= 0:
            raise ValueError("queries_per_slice must be > 0")
        if pad_candidates_per_query < 0:
            raise ValueError("pad_candidates_per_query must be >= 0")

        accepted, rejected = self.admit_candidates(batch.candidates, batch.window)
        grouped: dict[str, list[GasketCandidate]] = defaultdict(list)
        for cand in accepted:
            grouped[cand.query_id].append(cand)

        ordered_queries = sorted(grouped.keys())
        slices: list[MicroBatchSlice] = []
        total_padding_added = 0
        pad_seq = 0

        for slice_idx, start in enumerate(range(0, max(1, len(ordered_queries)), queries_per_slice)):
            if not ordered_queries:
                break
            q_chunk = ordered_queries[start : start + queries_per_slice]
            slice_cands: list[GasketCandidate] = []
            valid_in_slice = 0
            pad_in_slice = 0
            for q_id in q_chunk:
                q_items = sorted(grouped[q_id], key=lambda c: c.profile_id)
                for item in q_items:
                    slice_cands.append(item)
                    if item.is_padding:
                        pad_in_slice += 1
                    else:
                        valid_in_slice += 1
                if pad_candidates_per_query > 0 and len(q_items) < pad_candidates_per_query:
                    needed = pad_candidates_per_query - len(q_items)
                    for _ in range(needed):
                        pad_seq += 1
                        slice_cands.append(
                            make_padding_candidate(q_id, pad_seq, batch.window.window_end_ms, batch.shard_id)
                        )
                        pad_in_slice += 1
                        total_padding_added += 1

            slices.append(
                MicroBatchSlice(
                    batch_id=batch.batch_id,
                    slice_index=slice_idx,
                    policy_version=batch.policy_version,
                    shard_id=batch.shard_id,
                    candidates=tuple(slice_cands),
                    valid_count=valid_in_slice,
                    padding_count=pad_in_slice,
                    query_ids=tuple(q_chunk),
                )
            )

        return IngestResult(
            batch_id=batch.batch_id,
            policy_version=batch.policy_version,
            total_received=len(batch.candidates),
            accepted_count=sum(1 for c in accepted if not c.is_padding),
            padding_added=total_padding_added + sum(1 for c in accepted if c.is_padding),
            rejected=tuple(rejected),
            slices=tuple(slices),
        )

    def build_all_padding_slice(
        self,
        batch_id: str,
        policy_version: str,
        query_id: str,
        slot_count: int,
        window_end_ms: int,
        shard_id: str = "shard-0",
    ) -> MicroBatchSlice:
        """Create an explicitly all-padding micro-batch slice for boundary checks."""
        if slot_count <= 0:
            raise ValueError("slot_count must be > 0")
        pads = tuple(
            make_padding_candidate(query_id, idx + 1, window_end_ms, shard_id)
            for idx in range(slot_count)
        )
        return MicroBatchSlice(
            batch_id=batch_id,
            slice_index=0,
            policy_version=policy_version,
            shard_id=shard_id,
            candidates=pads,
            valid_count=0,
            padding_count=slot_count,
            query_ids=(query_id,),
        )

    def merge_shards(self, batches: Iterable[CurtainQueryBatch], merged_batch_id: str) -> CurtainQueryBatch:
        """Combine multiple shard batches sharing the same policy version into one batch."""
        batch_list = list(batches)
        if not batch_list:
            raise ValueError("at least one shard batch is required")
        ref = batch_list[0]
        merged_cands: list[GasketCandidate] = []
        for b in batch_list:
            if b.policy_version != ref.policy_version:
                raise ValueError(
                    f"policy_version mismatch across shards: {b.policy_version} != {ref.policy_version}"
                )
            merged_cands.extend(b.candidates)
        return CurtainQueryBatch(
            batch_id=merged_batch_id,
            policy_version=ref.policy_version,
            window=ref.window,
            candidates=tuple(merged_cands),
            shard_id="merged",
        )
