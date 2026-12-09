"""Unit tests for HTTP API route dispatch and ephemeral ThreadingHTTPServer smoke check."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService
from gasket_fit_rank.http_api import create_http_server, dispatch_request
from gasket_fit_rank.seal_reconcile_log import SealReconcileLogService


def _sample_batch_payload(batch_id: str = "HTTP-B1", policy_version: str = "v1.0.0") -> dict:
    return {
        "batch_id": batch_id,
        "policy_version": policy_version,
        "window": {"window_start_ms": 1000, "window_end_ms": 5000, "late_grace_ms": 1000},
        "queries_per_slice": 2,
        "candidates": [
            {
                "query_id": "Q1",
                "profile_id": "EPDM-A",
                "event_ts_ms": 2000,
                "shore_hardness": 64.0,
                "compression_set_pct": 18.0,
                "wind_load_kpa": 3.0,
                "uv_aging_margin": 68.0,
                "fit_relevance": 1.0,
            },
            {
                "query_id": "Q1",
                "profile_id": "EPDM-B",
                "event_ts_ms": 2000,
                "shore_hardness": 74.0,
                "compression_set_pct": 24.0,
                "wind_load_kpa": 4.0,
                "uv_aging_margin": 72.0,
                "fit_relevance": 0.2,
            },
        ],
    }


class TestHttpApi(unittest.TestCase):
    """Tests for direct HTTP route handlers and live socket probe."""

    def setUp(self) -> None:
        self.svc = SealReconcileLogService(GasketCkptWalService(":memory:"))

    def tearDown(self) -> None:
        self.svc.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        st_h, body_h = dispatch_request("GET", "/healthz", None, self.svc)
        st_r, body_r = dispatch_request("GET", "/routes", None, self.svc)
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(st_r, 200)
        self.assertEqual(len(body_r["routes"]), 9)

    def test_post_batches_and_get_state_and_audit(self) -> None:
        st, rep = dispatch_request("POST", "/api/v1/gasket/batches", _sample_batch_payload(), self.svc)
        self.assertEqual(st, 200)
        self.assertEqual(rep["status"], "committed")

        st_s, state = dispatch_request("GET", "/api/v1/gasket/state", None, self.svc)
        self.assertEqual(st_s, 200)
        self.assertEqual(state["total_checkpoints"], 1)

        st_a, audit = dispatch_request("GET", "/api/v1/gasket/audit", None, self.svc)
        self.assertEqual(st_a, 200)
        self.assertGreaterEqual(len(audit["entries"]), 1)

    def test_rollback_endpoint_and_stale_conflict_409(self) -> None:
        self.svc.ledger.register_policy("v2.0.0", (0.5, -0.3, 0.3, 0.2), activate=True)
        dispatch_request("POST", "/api/v1/gasket/batches", _sample_batch_payload("HTTP-V2", "v2.0.0"), self.svc)

        st_rb, rb = dispatch_request(
            "POST", "/api/v1/gasket/policies/rollback", {"target_version": "v1.0.0"}, self.svc
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["frozen_checkpoints"], 1)

        st_stale, err = dispatch_request(
            "POST", "/api/v1/gasket/batches", _sample_batch_payload("HTTP-STALE", "v2.0.0"), self.svc
        )
        self.assertEqual(st_stale, 409)
        self.assertEqual(err["error"], "stale_policy")

    def test_unknown_route_returns_404(self) -> None:
        st, body = dispatch_request("GET", "/api/v1/unknown", None, self.svc)
        self.assertEqual(st, 404)
        self.assertEqual(body["error"], "not_found")

    def test_bad_rollback_payload_returns_400(self) -> None:
        st, body = dispatch_request("POST", "/api/v1/gasket/policies/rollback", {}, self.svc)
        self.assertEqual(st, 400)
        self.assertEqual(body["error"], "bad_request")

    def test_slot_registration_sharing_and_alert_routes(self) -> None:
        st, slot_a = dispatch_request(
            "POST",
            "/api/v1/gasket/slots",
            {
                "slot_id": "slot-scarce",
                "profile_family": "EPDM-A",
                "wind_zone": "WZ1",
                "native_healthy_count": 2,
            },
            self.svc,
        )
        self.assertEqual(st, 200)
        self.assertEqual(slot_a["slot_id"], "slot-scarce")
        dispatch_request(
            "POST",
            "/api/v1/gasket/slots",
            {
                "slot_id": "slot-rich",
                "profile_family": "EPDM-A",
                "wind_zone": "WZ1",
                "native_healthy_count": 12,
            },
            self.svc,
        )

        st_sh, sharing = dispatch_request(
            "GET", "/api/v1/gasket/sharing?target_slot_id=slot-scarce", None, self.svc
        )
        self.assertEqual(st_sh, 200)
        self.assertTrue(sharing["approved"])
        self.assertEqual(sharing["donor_slot_ids"], ["slot-rich"])

        st_bad, bad = dispatch_request("GET", "/api/v1/gasket/sharing", None, self.svc)
        self.assertEqual(st_bad, 400)
        self.assertEqual(bad["error"], "bad_request")

        st_al, alerts = dispatch_request("GET", "/api/v1/gasket/alerts", None, self.svc)
        self.assertEqual(st_al, 200)
        self.assertEqual(alerts["alerts"], [])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.gasket_service.close()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
