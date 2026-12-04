"""Shape checks on the result files themselves, and on what the repo ships.

The point of these is that a result file is the evidence. If one is malformed,
or carries a score that is not a score, or the repository starts shipping the
dataset it is not allowed to redistribute, that should fail loudly rather than
sit in public.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

PAID = sorted(RESULTS.glob("arm45__*.json"))
ALL = sorted(RESULTS.glob("*.json"))


def load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def test_there_are_twelve_paid_runs():
    """Three models, two prompt styles, two labels."""
    assert len(PAID) == 12


@pytest.mark.parametrize("p", ALL, ids=lambda p: p.name)
def test_every_result_file_is_valid_json(p):
    assert isinstance(load(p), dict)


@pytest.mark.parametrize("p", PAID, ids=lambda p: p.name)
def test_scores_are_inside_their_range(p):
    d = load(p)
    for key in ("accuracy", "macro_f1", "weighted_f1"):
        assert 0.0 <= d[key] <= 1.0, f"{key} out of range in {p.name}"


@pytest.mark.parametrize("p", PAID, ids=lambda p: p.name)
def test_invalid_output_counts_are_consistent(p):
    d = load(p)
    assert 0 <= d["invalid_outputs"] <= d["n"]
    assert d["invalid_rate"] == pytest.approx(d["invalid_outputs"] / d["n"], abs=1e-9)


@pytest.mark.parametrize("p", PAID, ids=lambda p: p.name)
def test_cost_is_recomputable_from_the_token_counts(p):
    """The README claims costs are measured rather than estimated. That is only
    true if the stored dollar figure is the stored token counts times the stored
    prices, so recompute it."""
    d = load(p)
    tok, price = d["tokens"], d["prices_usd_per_mtok"]
    total = sum(tok[k] * price[k] for k in ("in", "out", "cache_write", "cache_read")) / 1e6
    assert d["cost_usd_measured"] == pytest.approx(total, abs=5e-5), (
        f"{p.name}: stored ${d['cost_usd_measured']} but the tokens imply ${total:.4f}"
    )


@pytest.mark.parametrize("p", PAID, ids=lambda p: p.name)
def test_every_paid_run_records_how_thinking_was_configured(p):
    """Thinking is the cause of the reliability finding, so a run that does not
    say how it was set cannot be interpreted."""
    d = load(p)
    assert "thinking" in d or "thinking_setting" in d, f"{p.name} does not record it"


@pytest.mark.parametrize("p", PAID, ids=lambda p: p.name)
def test_no_prompt_ever_contained_a_test_row(p):
    """Few-shot examples come from the training split only. If this number ever
    exceeds zero on a plain run, or the field disappears, the comparison is
    contaminated."""
    d = load(p)
    expected = 0 if d["arm"] == "frontier_plain" else d["examples_in_prompt"]
    assert d["examples_in_prompt"] == expected
    if d["arm"] == "frontier_examples":
        assert d["examples_in_prompt"] > 0


def tracked_files() -> list[str]:
    """What git actually ships, which is the only thing that matters here.
    Walking the filesystem would sweep up the virtualenv."""
    out = subprocess.run(["git", "ls-files"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line]


def test_the_dataset_is_not_redistributed():
    """CC BY-NC. Shipping it, or a model trained on it, would put non-commercial
    material inside an MIT repository."""
    for name in tracked_files():
        assert not name.endswith(".csv"), f"{name} looks like shipped ticket data"
        assert not name.endswith(".joblib"), f"{name} is a trained model"
        assert not name.endswith(".env"), f"{name} could hold a key"


def test_the_licence_and_the_data_notice_are_both_present():
    licence = (ROOT / "LICENSE").read_text()
    assert "MIT License" in licence
    # the carve-out lives in NOTICE so GitHub can still detect the licence
    notice = (ROOT / "NOTICE").read_text()
    assert "CC BY-NC" in notice
    assert "10.57967/hf/6184" in notice


def test_no_api_key_or_personal_path_is_committed():
    pattern = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}|/Users/[a-z]+/|AKIA[0-9A-Z]{16}")
    for name in tracked_files():
        p = ROOT / name
        if p.suffix not in {".py", ".md", ".json", ".sh", ".ipynb", ".txt", ".html"}:
            continue
        hit = pattern.search(p.read_text(errors="ignore"))
        assert not hit, f"{name} contains {hit.group(0)!r}"
