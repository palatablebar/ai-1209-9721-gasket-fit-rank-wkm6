"""Data contracts and domain errors for SQLite WAL policy and checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass


class PolicyConflictError(RuntimeError):
    """Raised when optimistic lock revision or idempotency payload digest mismatches."""


class StalePolicyError(RuntimeError):
    """Raised when an operation references an inactive, superseded, or frozen policy."""


@dataclass(frozen=True)
class GasketPolicyRecord:
    """Versioned EPDM gasket ranking policy snapshot stored in WAL ledger."""

    version_id: str
    revision: int
    learning_rate: float
    lr_decay: float
    max_grad_norm: float
    min_scale_floor: float
    weights: tuple[float, float, float, float]
    is_active: bool
    frozen: bool
    created_at_ms: int


@dataclass(frozen=True)
class BatchCommitRecord:
    """Persisted batch execution record bound to a policy version and digest."""

    batch_id: str
    policy_version: str
    policy_revision: int
    payload_digest: str
    valid_queries: int
    quarantined_count: int
    frozen: bool
    retracted: bool
    committed_at_ms: int


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted ranking weight checkpoint produced after a batch commit."""

    checkpoint_id: str
    batch_id: str
    policy_version: str
    policy_revision: int
    step_index: int
    weights: tuple[float, float, float, float]
    mean_loss: float
    frozen: bool
    created_at_ms: int


@dataclass(frozen=True)
class RetractionRecord:
    """Record of a late batch retraction and frozen downstream checkpoints."""

    retraction_id: str
    batch_id: str
    reason: str
    frozen_checkpoints: int
    retracted_at_ms: int


@dataclass(frozen=True)
class CommitResult:
    """Outcome of committing a batch and checkpoint into the WAL ledger."""

    status: str
    deduplicated: bool
    batch_id: str
    policy_version: str
    policy_revision: int
    checkpoint_id: str
    weights: tuple[float, float, float, float]


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back active policy to a prior version."""

    target_version: str
    new_revision: int
    restored_weights: tuple[float, float, float, float]
    frozen_batches: int
    frozen_checkpoints: int
