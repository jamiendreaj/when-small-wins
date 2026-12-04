"""Load the deployed service and record what it actually costs to serve.

Measures the three things the study's arithmetic could not:
  * cold start, by hitting a service that has scaled to zero
  * latency under concurrency, as percentiles rather than an average
  * tickets served, so a monthly bill can be divided by it

Usage:
    python deploy/loadtest/run.py --url https://... --requests 2000 --workers 16
    python deploy/loadtest/run.py --url ... --requests 20 --batch 100
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

# Real tickets if the dataset is present, otherwise a small built-in sample, so
# this runs for anyone who clones the repo without the CC BY-NC data.
FALLBACK = [
    "the vpn drops every ten minutes and I cannot join calls",
    "I was charged twice for my subscription this month",
    "please add a second seat to our plan",
    "I want to return the keyboard I bought last week",
    "the export button does nothing on the reports page",
    "Die Software stuerzt ab, wenn ich einen Bericht exportieren moechte",
]


def sample_tickets(n: int) -> list[str]:
    path = ROOT / "data" / "splits" / "test.csv"
    if path.exists():
        import csv
        with path.open(newline="", encoding="utf-8") as f:
            rows = [r["text"] for r in csv.DictReader(f) if r.get("text")]
        random.seed(42)
        return [random.choice(rows) for _ in range(n)]
    return [FALLBACK[i % len(FALLBACK)] for i in range(n)]


def post(url: str, payload: dict, timeout: float = 30.0) -> tuple[float, int]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
            return time.perf_counter() - t0, r.status
    except urllib.error.HTTPError as e:
        return time.perf_counter() - t0, e.code
    except Exception:
        return time.perf_counter() - t0, 0


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))
    return xs[k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="service base url, no trailing slash")
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=0,
                    help="tickets per request; 0 means one at a time")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # Cold start: the first call after the service has been idle. Measured on
    # its own, before any concurrency, or it disappears into the percentiles.
    print("cold start (first call after idle)...")
    cold, status = post(f"{base}/predict", {"text": sample_tickets(1)[0]})
    print(f"  {cold * 1000:.0f} ms  (http {status})")

    per_call = max(1, args.batch)
    tickets = sample_tickets(args.requests * per_call)
    if args.batch:
        calls = [{"texts": tickets[i:i + args.batch]}
                 for i in range(0, len(tickets), args.batch)]
        endpoint = f"{base}/predict/batch"
    else:
        calls = [{"text": t} for t in tickets[:args.requests]]
        endpoint = f"{base}/predict"

    print(f"\n{len(calls)} requests, {args.workers} at a time, "
          f"{'batched ' + str(args.batch) if args.batch else 'one ticket each'}")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda c: post(endpoint, c), calls))
    wall = time.perf_counter() - started

    ok = [d for d, s in results if s == 200]
    bad = [s for _, s in results if s != 200]
    served = len(ok) * per_call

    out = {
        "url": base,
        "cold_start_ms": round(cold * 1000, 1),
        "requests": len(calls),
        "batch_size": per_call,
        "tickets_served": served,
        "workers": args.workers,
        "failed": len(bad),
        "failure_codes": sorted(set(bad)),
        "wall_seconds": round(wall, 2),
        "tickets_per_second": round(served / wall, 1) if wall else None,
        "latency_ms": {
            "p50": round(pct(ok, 50) * 1000, 2),
            "p90": round(pct(ok, 90) * 1000, 2),
            "p95": round(pct(ok, 95) * 1000, 2),
            "p99": round(pct(ok, 99) * 1000, 2),
            "max": round(max(ok) * 1000, 2) if ok else None,
            "mean": round(statistics.mean(ok) * 1000, 2) if ok else None,
        },
    }

    print(f"\n  served        {served:,} tickets in {wall:.1f}s")
    print(f"  throughput    {out['tickets_per_second']:,} tickets/sec")
    print(f"  latency p50   {out['latency_ms']['p50']} ms")
    print(f"          p95   {out['latency_ms']['p95']} ms")
    print(f"          p99   {out['latency_ms']['p99']} ms")
    if bad:
        print(f"  FAILED        {len(bad)} ({out['failure_codes']})")

    dest = pathlib.Path(args.out) if args.out else (
        ROOT / "results" / f"loadtest__{'batch' if args.batch else 'single'}.json")
    dest.write_text(json.dumps(out, indent=2))
    try:
        shown = dest.relative_to(ROOT)
    except ValueError:          # --out pointed somewhere outside the repo
        shown = dest
    print(f"\nwritten -> {shown}")
    print("\nDivide this month's bill by tickets_served for the real cost per "
          "ticket, then compare it with the crossover in the README.")


if __name__ == "__main__":
    main()
