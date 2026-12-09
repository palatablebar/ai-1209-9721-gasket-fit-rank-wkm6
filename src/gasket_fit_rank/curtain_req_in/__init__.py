"""Curtain-wall EPDM gasket request ingestion and micro-batch slicing subpackage."""

from gasket_fit_rank.curtain_req_in.contracts import (
    CurtainQueryBatch,
    GasketCandidate,
    IngestResult,
    MicroBatchSlice,
    WindowRejection,
    WindowSpec,
)
from gasket_fit_rank.curtain_req_in.service import CurtainReqInService

__all__ = [
    "CurtainQueryBatch",
    "CurtainReqInService",
    "GasketCandidate",
    "IngestResult",
    "MicroBatchSlice",
    "WindowRejection",
    "WindowSpec",
]
