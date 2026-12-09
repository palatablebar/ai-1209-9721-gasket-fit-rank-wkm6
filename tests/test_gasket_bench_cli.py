"""Unit tests for gasket_bench_cli 5-way parity, fault replay, bench, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from gasket_fit_rank.cli import main as cli_main
from gasket_fit_rank.gasket_bench_cli import GasketBenchService
from gasket_fit_rank.gasket_ckpt_wal import GasketCkptWalService


class TestGasketBenchCli(unittest.TestCase):
    """Tests for 5-way equivalence verifier, fault replay, linear bench, and CLI subcommands."""

    def setUp(self) -> None:
        self.bench = GasketBenchService()

    def test_five_way_parity_all_modes_match(self) -> None:
        ledger = GasketCkptWalService(":memory:")
        policy = ledger.ensure_default_policy()
        batch = self.bench.generate_batch(num_queries=12, cands_per_query=4, seed=42)
        parity = self.bench.verify_five_way_parity(batch, policy, micro_batch_size=3, pad_per_query=6)
        ledger.close()
        self.assertTrue(parity.all_matched)
        self.assertEqual(len(parity.modes), 5)
        self.assertLessEqual(parity.max_weight_diff, 1e-12)
        self.assertLessEqual(parity.max_loss_diff, 1e-12)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        report = self.bench.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertEqual(report.passed_cases, report.total_cases)
        self.assertGreaterEqual(report.total_cases, 6)

    def test_linear_bench_reports_finite_metrics(self) -> None:
        metrics = self.bench.run_linear_bench(items=400, batch_size=40)
        self.assertEqual(metrics.items, 400)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_way_parity"]["all_matched"])

    def test_cli_bench_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "200", "--batch-size", "40"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["items"], 200)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli_main([cmd])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
