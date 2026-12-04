"""The cost arithmetic, which is the one claim a reader is most likely to reuse.

Pure functions, no dataset, no network.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from crossover import (  # noqa: E402
    GPU_PRICES,
    HOURS_PER_MONTH,
    capacity_per_month,
    crossover_volume,
)


def test_a_month_is_billed_as_always_on():
    """730 hours, not 160. A latency-sensitive service cannot scale to zero,
    and quietly using business hours would halve every crossover figure."""
    assert HOURS_PER_MONTH == 730


def test_crossover_is_fixed_cost_over_variable_cost():
    # $1/hr for 730 hours is $730 a month. At $1 per 1,000 tickets, the API
    # costs $730 at 730,000 tickets, so that is where they meet.
    assert crossover_volume(1.0, 1.0) == pytest.approx(730_000)


def test_crossover_scales_linearly_with_the_gpu_rate():
    """The README states this explicitly, and it is why quoting a volume
    without quoting the hourly rate is meaningless."""
    base = crossover_volume(0.35, 0.5)
    assert crossover_volume(0.70, 0.5) == pytest.approx(base * 2)
    assert crossover_volume(1.05, 0.5) == pytest.approx(base * 3)


def test_a_cheaper_api_pushes_the_crossover_further_out():
    cheap = crossover_volume(0.35, 0.0252)   # Haiku, plain
    dear = crossover_volume(0.35, 1.0852)    # Opus, few-shot
    assert cheap > dear
    assert cheap / dear == pytest.approx(1.0852 / 0.0252, rel=1e-6)


def test_a_free_method_never_crosses_over():
    assert crossover_volume(0.35, 0.0) is None


def test_capacity_uses_seconds_in_the_same_month():
    assert capacity_per_month(1.0) == pytest.approx(3600 * HOURS_PER_MONTH)


def test_the_verified_gpu_rate_is_still_in_the_sweep():
    """Only one rate was confirmed against a provider's own pricing page.
    If it ever drops out of the table, the README's headline figures lose
    their source."""
    assert any("verified" in k and "0.35" in k for k in GPU_PRICES)
    assert 0.35 in GPU_PRICES.values()


def test_published_crossover_file_agrees_with_the_formula():
    d = json.loads((ROOT / "results" / "crossover.json").read_text())
    assert d["hours_per_month"] == HOURS_PER_MONTH
    rates = d["gpu_prices_usd_per_hour"]
    for label, by_rate in d["by_label"].items():
        for arm, per_rate in by_rate["crossovers"].items():
            for rate_name, volume in per_rate.items():
                hourly = rates[rate_name]
                # recover the api cost the file implies, then round-trip it
                implied = (hourly * HOURS_PER_MONTH) / volume * 1000
                assert crossover_volume(hourly, implied) == pytest.approx(volume, rel=1e-9), \
                    f"{label}/{arm}/{rate_name} does not satisfy the published formula"


def test_throughput_never_decides_it():
    """One T4 serves far more than any crossover volume, so the choice is
    about money and not about capacity. The README says so; check it."""
    enc = json.loads((ROOT / "results" / "arm2_small_text_sorter__type.json").read_text())
    per_month = capacity_per_month(enc["test"]["tickets_per_second"])
    biggest = max(
        v
        for by_label in json.loads((ROOT / "results" / "crossover.json").read_text())["by_label"].values()
        for per_rate in by_label["crossovers"].values()
        for v in per_rate.values()
    )
    assert per_month > biggest
