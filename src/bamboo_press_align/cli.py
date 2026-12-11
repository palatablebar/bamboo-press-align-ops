"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.http_api import create_http_server
from bamboo_press_align.press_replay_audit import (
    PressReplayAuditService,
    generate_press_readings,
)


def _cmd_demo(args: argparse.Namespace) -> int:
    pipeline = BambooPressPipeline(db_path=args.db)
    try:
        batch_1 = generate_press_readings(count=12, seed=1507, resin_rev=1)
        batch_2 = generate_press_readings(count=12, seed=1508, resin_rev=2)
        res_1 = pipeline.ingest_batch("press-cycle-001", batch_1, expected_revision=0)
        res_2 = pipeline.ingest_batch("press-cycle-002", batch_2, expected_revision=1)
        state = pipeline.get_state()

        def _summarize(res: dict[str, object]) -> dict[str, object]:
            gate = res["gate_decision"]  # type: ignore[index]
            return {
                "revision_id": res["revision_id"],
                "event_type": res["event_type"],
                "valid_samples": res["valid_samples"],
                "clean_samples": res["clean_samples"],
                "quarantined_excluded_samples": res["quarantined_excluded_samples"],
                "clean_batch_parity_digest": res["clean_batch_parity_digest"],
                "drift_status": res["drift_status"],
                "gate_action": gate["action"],  # type: ignore[index]
                "gate_reasons": gate["reasons"],  # type: ignore[index]
                "rationale": res["disposition_rationale"],
            }

        output = {
            "command": "demo",
            "batch_1": _summarize(res_1),
            "batch_2": _summarize(res_2),
            "current_revision": state["current_revision"],
            "cumulative_sample_count": state["cumulative_sample_count"],
            "staged_buffer": state["staged_buffer"],
            "weights": state["weight_state"]["weights"],  # type: ignore[index]
            "parity_digest": state["parity_digest"],
        }
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0
    finally:
        pipeline.close()


def _cmd_bench(args: argparse.Namespace) -> int:
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_benchmark(items=args.items, batches=args.batches)
    payload = {"command": "bench", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_fault_replay(args: argparse.Namespace) -> int:
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_fault_replay()
    payload = {"command": "fault-replay", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _cmd_perf_guard(args: argparse.Namespace) -> int:
    auditor = PressReplayAuditService(shard_count=args.shards)
    report = auditor.run_performance_guard(items=args.items, batches=args.batches)
    payload = {"command": "perf-guard", **report.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if report.passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    pipeline = BambooPressPipeline(db_path=args.db)
    auditor = PressReplayAuditService(shard_count=args.shards)
    server = create_http_server(
        host=args.host,
        port=args.port,
        pipeline=pipeline,
        auditor=auditor,
    )
    actual_host, actual_port = server.server_address[:2]
    print(
        json.dumps(
            {
                "command": "serve",
                "listening": f"http://{actual_host}:{actual_port}",
                "db": args.db,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        pipeline.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for bamboo_press_align subcommands."""
    parser = argparse.ArgumentParser(
        prog="bamboo-press-align",
        description="Multi-daylight bamboo scrimber hot-press micro-batch alignment CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run a multi-batch bamboo hot-press alignment walkthrough.")
    p_demo.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:).")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and tracemalloc memory.")
    p_bench.add_argument("--items", type=int, default=800, help="Total platen readings to process.")
    p_bench.add_argument("--batches", type=int, default=16, help="Number of micro-batches.")
    p_bench.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_bench.set_defaults(func=_cmd_bench)

    p_fault = sub.add_parser(
        "fault-replay",
        help="Verify six-mode parity, late revocation, rollback fencing, and lock conflicts.",
    )
    p_fault.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_fault.set_defaults(func=_cmd_fault_replay)

    p_perf = sub.add_parser(
        "perf-guard",
        help="Enforce per-1000-billet time and peak-memory ceilings against the frozen baseline.",
    )
    p_perf.add_argument("--items", type=int, default=800, help="Total platen readings to process.")
    p_perf.add_argument("--batches", type=int, default=16, help="Number of micro-batches.")
    p_perf.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_perf.set_defaults(func=_cmd_perf_guard)

    p_serve = sub.add_parser("serve", help="Start the standard-library HTTP API server.")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    p_serve.add_argument("--db", default=":memory:", help="SQLite WAL database path.")
    p_serve.add_argument("--shards", type=int, default=4, help="Canonical shard count.")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
