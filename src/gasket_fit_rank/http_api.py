"""Standard-library ThreadingHTTPServer API and direct route dispatcher."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any
from urllib.parse import urlparse

from gasket_fit_rank.gasket_ckpt_wal import (
    GasketCkptWalService,
    PolicyConflictError,
    StalePolicyError,
)
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService

ROUTES = (
    {"method": "GET", "path": "/healthz", "description": "Service and WAL ledger health probe"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/gasket/state", "description": "Active policy version, weights, and freeze stats"},
    {"method": "POST", "path": "/api/v1/gasket/batches", "description": "Submit gasket profile batch for ranking update"},
    {"method": "POST", "path": "/api/v1/gasket/policies/rollback", "description": "Roll back active policy version and freeze stale checkpoints"},
    {"method": "GET", "path": "/api/v1/gasket/audit", "description": "Fetch reconciliation summary and audit journal entries"},
)


def dispatch_request(
    method: str,
    raw_path: str,
    payload: dict[str, Any] | None,
    service: SealReconcileLogService,
) -> tuple[int, dict[str, Any]]:
    """Pure in-process request dispatcher for HTTP endpoints."""
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    verb = method.upper()

    try:
        if verb == "GET" and path == "/healthz":
            state = service.get_state_snapshot()
            return 200, {
                "status": "ok",
                "active_version": state["active_version"],
                "revision": state["revision"],
            }

        if verb == "GET" and path == "/routes":
            return 200, {"routes": list(ROUTES)}

        if verb == "GET" and path == "/api/v1/gasket/state":
            return 200, service.get_state_snapshot()

        if verb == "GET" and path == "/api/v1/gasket/audit":
            summary = service.get_audit_summary(limit=50)
            return 200, {
                "active_version": summary.active_version,
                "active_revision": summary.active_revision,
                "active_weights": list(summary.active_weights),
                "total_checkpoints": summary.total_checkpoints,
                "frozen_checkpoints": summary.frozen_checkpoints,
                "entries": list(summary.entries),
            }

        if verb == "POST" and path == "/api/v1/gasket/batches":
            body = payload or {}
            if "policy_version" not in body or not body["policy_version"]:
                body = dict(body)
                body["policy_version"] = service.ledger.get_active_policy().version_id
            batch = service.ingestor.parse_raw_batch(body)
            queries_per_slice = int(body.get("queries_per_slice", 4))
            pad_per_query = int(body.get("pad_candidates_per_query", 0))
            step_index = int(body.get("step_index", 0))
            expected_rev = body.get("expected_revision")
            if expected_rev is not None:
                expected_rev = int(expected_rev)
            report = service.process_batch(
                batch,
                queries_per_slice=queries_per_slice,
                pad_candidates_per_query=pad_per_query,
                expected_revision=expected_rev,
                step_index=step_index,
            )
            return 200, report.to_dict()

        if verb == "POST" and path == "/api/v1/gasket/policies/rollback":
            body = payload or {}
            target_version = str(body.get("target_version", "")).strip()
            if not target_version:
                return 400, {"error": "bad_request", "detail": "target_version is required"}
            expected_rev = body.get("expected_revision")
            if expected_rev is not None:
                expected_rev = int(expected_rev)
            rb = service.rollback_policy(target_version, expected_revision=expected_rev)
            return 200, {
                "status": "rolled_back",
                "target_version": rb.target_version,
                "new_revision": rb.new_revision,
                "restored_weights": list(rb.restored_weights),
                "frozen_batches": rb.frozen_batches,
                "frozen_checkpoints": rb.frozen_checkpoints,
            }

        return 404, {"error": "not_found", "path": path, "method": verb}

    except PolicyConflictError as exc:
        return 409, {"error": "policy_conflict", "detail": str(exc)}
    except StalePolicyError as exc:
        return 409, {"error": "stale_policy", "detail": str(exc)}
    except (ValueError, TypeError) as exc:
        return 400, {"error": "bad_request", "detail": str(exc)}


class GasketThreadingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared SealReconcileLogService instance."""

    def __init__(self, server_address: tuple[str, int], service: SealReconcileLogService) -> None:
        self.gasket_service = service
        super().__init__(server_address, GasketRequestHandler)


class GasketRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 JSON request handler for gasket_fit_rank endpoints."""

    server: GasketThreadingServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any] | None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        status, body = dispatch_request("GET", self.path, None, self.server.gasket_service)
        self._send_json(status, body)

    def do_POST(self) -> None:
        try:
            payload = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
            return
        status, body = dispatch_request("POST", self.path, payload, self.server.gasket_service)
        self._send_json(status, body)


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> GasketThreadingServer:
    """Create a configured ThreadingHTTPServer bound to the given address and WAL DB."""
    resolved_db = db_path or os.environ.get("GASKET_DB_PATH", ":memory:")
    ledger = GasketCkptWalService(resolved_db)
    service = SealReconcileLogService(ledger=ledger)
    return GasketThreadingServer((host, port), service)
