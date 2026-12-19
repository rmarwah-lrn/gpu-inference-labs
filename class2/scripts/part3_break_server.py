
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from typing import Optional

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.client_utils import DEFAULT_BASE_URL, fetch_metrics
from lib.load_test import LoadResult, print_load_result, run_load_test, sweep_concurrency


def _row(phase: str, result: LoadResult) -> dict:
    return {
        "phase": phase,
        "concurrency": result.concurrency,
        "completed": result.completed,
        "errors": result.errors,
        "oom": result.oom_errors,
        "avg_ttft_ms": round(result.avg_ttft_ms, 1),
        "p95_ttft_ms": round(result.p95_ttft_ms, 1),
        "avg_tok_s": round(result.avg_tokens_per_sec, 1),
    }


def _extract_inflight(data: dict) -> tuple[object, object]:
    active = data.get("active_requests", data.get("queue_depth"))
    if active is None and isinstance(data.get("stats"), dict):
        active = data["stats"].get("count")
    gpu = data.get("gpu", data.get("kv"))
    return active, gpu


async def _observe_metrics(metrics_url: str, stop: asyncio.Event, interval: float = 0.25) -> None:
    peak_active = None
    last_active = object()
    started = time.perf_counter()

    while not stop.is_set():
        try:
            data = await fetch_metrics(metrics_url)
            active, gpu = _extract_inflight(data)
            if active is not None and (active != last_active or float(active) > 0.0):
                last_active = active
                elapsed = time.perf_counter() - started
                print(f"[metrics +{elapsed:.1f}s] active={active} gpu/kv={gpu}")
            if active is not None and (peak_active is None or float(active) > float(peak_active)):
                peak_active = active
        except Exception:
            pass

        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            continue


async def main_async(
    base_url: str,
    *,
    sweep_only: bool,
    metrics_url: Optional[str],
    observe: bool,
    metrics_interval: float,
    sweep_delay_s: float,
    sweep_long_context: bool,
    sweep_max_tokens: int,
    sweep_context_tokens: int,
) -> None:
    rows = []
    stop = asyncio.Event()
    observer = None

    print("Part 3 — Break the server")
    print(f"Target: {base_url}\n")

    if observe and metrics_url:
        print(f"Observing metrics: {metrics_url}\n")
        observer = asyncio.create_task(
            _observe_metrics(metrics_url, stop, interval=metrics_interval)
        )

    if not sweep_only:
        print("Step 1/3 — Baseline (1 request, normal prompt)")
        baseline = await run_load_test(base_url=base_url, concurrency=1, num_requests=1)
        print_load_result("baseline", baseline)
        rows.append(_row("baseline", baseline))

        print("\nStep 2/3 — Long context (1 request, ~1500 tokens)")
        long_ctx = await run_load_test(
            base_url=base_url, concurrency=1, num_requests=1, long_context=True
        )
        print_load_result("long-context", long_ctx)
        rows.append(_row("long-context", long_ctx))

        print("\nStep 3/3 — Concurrency sweep (4 → 8 → 16 → 32)")
        print("Start part5_observability.py now if you have not already.\n")
    else:
        print("Concurrency sweep only (4 → 8 → 16 → 32)\n")

    if observe and sweep_delay_s > 0:
        print(f"Waiting {sweep_delay_s:.1f}s before the concurrency sweep so metrics can settle...\n")
        await asyncio.sleep(sweep_delay_s)

    sweep = await sweep_concurrency(
        base_url,
        [4, 8, 16, 32],
        long_context=sweep_long_context,
        max_tokens=sweep_max_tokens,
        context_tokens=sweep_context_tokens,
    )
    for level, result in zip([4, 8, 16, 32][: len(sweep)], sweep):
        rows.append(_row(f"conc-{level}", result))

    if observer is not None:
        stop.set()
        await observer

    df = pd.DataFrame(rows)
    print("\n--- Your results (save this table) ---")
    print(df.to_markdown(index=False))
    print()
    if metrics_url:
        print("Also capture (during the sweep, while metrics are being polled):")
        print("  • Screenshot of /metrics with active_requests > 0")
        print("  • nvidia-smi showing GPU memory climbing")
    else:
        print("Tip: set METRICS_URL or pass --metrics-url to watch inflight metrics during the sweep.")
    print()
    print("Questions to answer:")
    print("  1. At what concurrency did TTFT spike or errors appear?")
    print("  2. Did GPU memory keep climbing even if utilization stayed low?")
    print("  3. What failed first — latency or OOM?")


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 3 — break the naive server")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("TARGET_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible base URL (default: http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--sweep-only",
        action="store_true",
        help="Skip baseline + long-context single requests; run concurrency sweep only",
    )
    parser.add_argument(
        "--metrics-url",
        default=os.environ.get("METRICS_URL"),
        help="Optional server root URL for live metrics sampling during the sweep",
    )
    parser.add_argument(
        "--no-observe",
        action="store_true",
        help="Disable live metrics sampling even when --metrics-url is set",
    )
    parser.add_argument(
        "--metrics-interval",
        type=float,
        default=0.25,
        help="Seconds between inflight metrics polls",
    )
    parser.add_argument(
        "--sweep-delay",
        type=float,
        default=1.5,
        help="Seconds to wait before the concurrency sweep when observing metrics",
    )
    parser.add_argument(
        "--sweep-long-context",
        action="store_true",
        help="Use the long-context prompt for the concurrency sweep as well",
    )
    parser.add_argument(
        "--sweep-max-tokens",
        type=int,
        default=64,
        help="Max tokens to generate for each sweep request",
    )
    parser.add_argument(
        "--sweep-context-tokens",
        type=int,
        default=1500,
        help="Approximate prompt length to use when --sweep-long-context is enabled",
    )
    args = parser.parse_args()
    asyncio.run(
        main_async(
            args.base_url,
            sweep_only=args.sweep_only,
            metrics_url=args.metrics_url,
            observe=bool(args.metrics_url) and not args.no_observe,
            metrics_interval=args.metrics_interval,
            sweep_delay_s=args.sweep_delay,
            sweep_long_context=args.sweep_long_context,
            sweep_max_tokens=args.sweep_max_tokens,
            sweep_context_tokens=args.sweep_context_tokens,
        )
    )


if __name__ == "__main__":
    main()
