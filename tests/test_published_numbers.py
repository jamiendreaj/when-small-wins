"""Every number printed in the README must still match the result files.

This is the test that matters most here. A study is only worth anything if the
figures in the write-up are the figures that were measured, and a README drifts
away from its data silently: nobody notices a stale decimal.

These checks were first run by hand before the repository was made public, and
they caught three real defects. Doing them by hand again on every edit is not a
plan, so they live here instead. No dataset and no API key required.
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text()


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def table_rows(heading: str) -> list[list[str]]:
    """Return the body rows of the first markdown table after a heading."""
    start = README.index(heading)
    rows = []
    for line in README[start:].splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):   # the ---|--- rule
                continue
            rows.append([re.sub(r"[*`]", "", c).strip() for c in cells])
        elif rows:
            break
    return rows[1:]   # drop the header row


def num(cell: str) -> float:
    return float(re.sub(r"[^0-9.]", "", cell))


# README row label -> (results file, how to read the score out of it)
CLEAN = {
    "word counting (TF-IDF + linear SVC), laptop CPU":
        ("arm1_wordcount__type.json", lambda d: d["arms"]["tfidf"]["test_small"]),
    "fine-tuned encoder (XLM-RoBERTa-base, 278M), Tesla T4":
        ("arm2_small_text_sorter__type.json", lambda d: d["test_small"]),
    "Sonnet, few-shot":
        ("arm45__examples__claude-sonnet-5-5__type.json", lambda d: d),
    "Haiku, few-shot":
        ("arm45__examples__claude-haiku-5-5__type.json", lambda d: d),
    "Opus, few-shot":
        ("arm45__examples__claude-opus-5-5__type.json", lambda d: d),
    "Sonnet, plain prompt":
        ("arm45__plain__claude-sonnet-5-5__type.json", lambda d: d),
    "Opus, plain prompt":
        ("arm45__plain__claude-opus-5-5__type.json", lambda d: d),
    "Haiku, plain prompt":
        ("arm45__plain__claude-haiku-5-5__type.json", lambda d: d),
    "Qwen2.5-1.5B untrained, just prompted, Tesla T4":
        ("arm3b_untrained_baseline__type.json", lambda d: d["test_small"]),
    "always guess the largest class":
        ("arm1_wordcount__type.json", lambda d: d["arms"]["majority_guess"]["test_small"]),
}

DIRTY = {
    "word counting, laptop CPU":
        ("arm1_wordcount__queue.json", lambda d: d["arms"]["tfidf"]["test_small"]),
    "Sonnet, few-shot":
        ("arm45__examples__claude-sonnet-5-5__queue.json", lambda d: d),
    "Haiku, few-shot":
        ("arm45__examples__claude-haiku-5-5__queue.json", lambda d: d),
    "Opus, few-shot":
        ("arm45__examples__claude-opus-5-5__queue.json", lambda d: d),
    "Sonnet, plain prompt":
        ("arm45__plain__claude-sonnet-5-5__queue.json", lambda d: d),
    "Haiku, plain prompt":
        ("arm45__plain__claude-haiku-5-5__queue.json", lambda d: d),
    "Opus, plain prompt":
        ("arm45__plain__claude-opus-5-5__queue.json", lambda d: d),
    "always guess the largest class":
        ("arm1_wordcount__queue.json", lambda d: d["arms"]["majority_guess"]["test_small"]),
}


@pytest.mark.parametrize("heading,mapping", [
    ("### The clean label (`type`, 4 classes)", CLEAN),
    ("### The dirty label (`queue`, 10 classes)", DIRTY),
])
def test_headline_tables_match_the_result_files(heading, mapping):
    rows = table_rows(heading)
    assert rows, f"no table found under {heading!r}"
    seen = 0
    for row in rows:
        label, acc, f1 = row[0], row[1], row[2]
        assert label in mapping, f"README row {label!r} has no result file mapped"
        fname, pick = mapping[label]
        got = pick(load(fname))
        assert round(got["accuracy"], 3) == pytest.approx(num(acc), abs=5e-4), \
            f"{label}: accuracy README {acc} vs measured {got['accuracy']}"
        assert round(got["macro_f1"], 3) == pytest.approx(num(f1), abs=5e-4), \
            f"{label}: macro-F1 README {f1} vs measured {got['macro_f1']}"
        seen += 1
    assert seen == len(mapping), "a mapped arm is missing from the README table"


@pytest.mark.parametrize("heading,mapping", [
    ("### The clean label (`type`, 4 classes)", CLEAN),
    ("### The dirty label (`queue`, 10 classes)", DIRTY),
])
def test_published_costs_match_the_measured_bill(heading, mapping):
    """Only the paid arms carry a dollar figure; the free ones must not."""
    for row in table_rows(heading):
        label, cost = row[0], row[4]
        fname, _ = mapping[label]
        d = load(fname)
        if cost.startswith("$"):
            assert "cost_usd_per_1000_tickets" in d, f"{label} quotes a price with no measurement"
            assert d["cost_usd_per_1000_tickets"] == pytest.approx(num(cost), abs=5e-5), \
                f"{label}: README {cost} vs measured {d['cost_usd_per_1000_tickets']}"
        else:
            assert "cost_usd_per_1000_tickets" not in d, \
                f"{label} has a measured price but the README hides it behind {cost!r}"


def test_invalid_output_table_matches_every_paid_run():
    rows = table_rows("## The reliability finding the price list does not show")
    assert len(rows) == 3, "expected one row per model"
    for row in rows:
        model = row[0].lower()
        for col, (style, label) in enumerate(
                [("plain", "type"), ("examples", "type"),
                 ("plain", "queue"), ("examples", "queue")], start=1):
            d = load(f"arm45__{style}__claude-{model}-5-5__{label}.json")
            assert d["invalid_outputs"] == int(num(row[col])), (
                f"{model} {style} {label}: README says {row[col]}, "
                f"file says {d['invalid_outputs']}")


def test_every_paid_run_graded_exactly_one_thousand_rows():
    """The whole comparison rests on every arm seeing the identical rows."""
    for p in RESULTS.glob("arm45__*.json"):
        assert load(p.name)["n"] == 1000, f"{p.name} did not grade 1,000 rows"


def test_claims_in_prose_still_hold():
    meta = json.loads((ROOT / "data" / "splits" / "meta.json").read_text())
    assert f"{meta['sizes']['train']:,}" in README, "training-set size in the prose is stale"
    assert f"{meta['class_counts_full']['Technical Support']:,}" in README
    assert str(meta["class_counts_full"]["General Inquiry"]) in README

    enc = load("arm2_small_text_sorter__type.json")
    minutes = round(enc["train_seconds"] / 60)
    assert f"**{minutes}\n minutes**" in README or f"{minutes}\nminutes" in README \
        or f"{minutes} minutes" in README or f"**{minutes}" in README, \
        f"README should say the encoder trained for about {minutes} minutes"


def test_both_encoder_runs_are_published_because_the_readme_cites_both():
    """The README states the encoder is not reproducible to the decimal and
    quotes two scores. Both runs have to be in the repository or the claim
    cannot be checked by a reader."""
    one = load("arm2_small_text_sorter__type.json")["test_small"]["macro_f1"]
    two = load("arm2_small_text_sorter__type__run2.json")["test_small"]["macro_f1"]
    assert one != two, "two runs that agree exactly would make the limitation wrong"
    for v in (one, two):
        assert f"{v:.3f}" in README, f"run scoring {v:.3f} is not quoted in the README"
