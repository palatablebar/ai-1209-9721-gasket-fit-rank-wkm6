"""Command-line interface for gasket_fit_rank (demo, bench, fault-replay/fuzz, serve)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from gasket_fit_rank.gasket_bench_cli import GasketBenchService
from gasket_fit_rank.http_api import create_http_server


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with all supported subcommands."""
    parser = argparse.ArgumentParser(
        prog="gasket_fit_rank",
        description="Curtain-wall EPDM gasket ranking and deterministic micro-batch gradient engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end gasket ranking demo and print JSON diagnostics")

    bench_p = sub.add_parser("bench", help="Run linear O(N) scaling and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of candidate records")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Target micro-batch size")

    guard_p = sub.add_parser(
        "guard",
        help="Compare sharing-enabled pipeline against the original 1000-item time/memory baseline",
    )
    guard_p.add_argument("--items", type=int, default=1000, help="Number of candidate records")
    guard_p.add_argument("--batch-size", type=int, default=50, help="Target micro-batch size")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run 5-way parity verifier and adversarial fault replay scenarios",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", default=None, help="SQLite WAL file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute CLI subcommand and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    bench_svc = GasketBenchService()

    if args.command == "demo":
        out = bench_svc.run_demo()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out["five_way_parity"]["all_matched"] else 1

    if args.command == "bench":
        metrics = bench_svc.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "guard":
        report = bench_svc.run_resource_guard(items=args.items, batch_size=args.batch_size)
        payload = report.to_dict()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        within = (
            report.elapsed_within_budget
            and report.memory_within_budget
            and report.linear_scaling_holds
            and report.weights_match
        )
        return 0 if within else 1

    if args.command in {"fault-replay", "fuzz"}:
        report = bench_svc.run_fault_replay()
        payload = {
            "total_cases": report.total_cases,
            "passed_cases": report.passed_cases,
            "all_passed": report.all_passed,
            "cases": [
                {"name": c.name, "passed": c.passed, "detail": c.detail}
                for c in report.cases
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "serve":
        db_path = args.db_path or os.environ.get("GASKET_DB_PATH", ":memory:")
        server = create_http_server(host=args.host, port=args.port, db_path=db_path)
        print(
            json.dumps(
                {"status": "listening", "host": args.host, "port": server.server_address[1], "db_path": db_path},
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.gasket_service.close()
            server.server_close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
