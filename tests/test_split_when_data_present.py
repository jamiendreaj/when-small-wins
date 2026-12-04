"""Checks on the split itself.

These need the dataset, which is CC BY-NC and deliberately not in the
repository, so they skip in CI and run on a machine that has fetched it.
Everything the comparison rests on is here: one split, made once, no row in two
places, and the same split every time.
"""
from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"

pytest.importorskip("pandas")
import pandas as pd  # noqa: E402

needs_data = pytest.mark.skipif(
    not (SPLITS / "train.csv").exists(),
    reason="dataset not fetched; run src/download_data.py then src/split.py",
)


@pytest.fixture(scope="module")
def parts():
    return {n: pd.read_csv(SPLITS / f"{n}.csv") for n in ("train", "val", "test", "test_small")}


@needs_data
def test_sizes_match_the_recorded_metadata(parts):
    import json
    meta = json.loads((SPLITS / "meta.json").read_text())
    for name, df in parts.items():
        assert len(df) == meta["sizes"][name], f"{name} is not the size meta.json records"


@needs_data
def test_no_ticket_appears_in_two_splits(parts):
    """If a training ticket leaks into test, every score in the study is wrong."""
    train, val, test = (set(parts[n]["text"]) for n in ("train", "val", "test"))
    assert not train & test, f"{len(train & test)} tickets are in both train and test"
    assert not train & val, f"{len(train & val)} tickets are in both train and val"
    assert not val & test, f"{len(val & test)} tickets are in both val and test"


@needs_data
def test_the_small_test_set_is_drawn_from_the_test_set(parts):
    """The paid arms are graded on test_small. It has to be part of test, or
    they are not being compared with the free arms at all."""
    assert set(parts["test_small"]["text"]) <= set(parts["test"]["text"])


@needs_data
def test_the_small_test_set_keeps_the_class_balance(parts):
    """Stratified, so macro-F1 on it means roughly what it means on the whole
    test set. Allow a few points of slack for rounding on small classes."""
    for col in ("type", "queue"):
        big = parts["test"][col].value_counts(normalize=True)
        small = parts["test_small"][col].value_counts(normalize=True)
        for cls in big.index:
            assert abs(big[cls] - small.get(cls, 0)) < 0.03, \
                f"{col}/{cls} is {small.get(cls, 0):.3f} in test_small vs {big[cls]:.3f} in test"


@needs_data
def test_rerunning_the_split_reproduces_it_exactly(parts, tmp_path):
    """Seed 42, stratified. A split that moves between runs would make every
    published number unreproducible."""
    import subprocess, sys, json, shutil
    full = ROOT / "data" / json.loads((SPLITS / "meta.json").read_text())["source_csv"]
    if not full.exists():
        pytest.skip("source csv not present")
    before = {n: parts[n]["text"].tolist() for n in parts}
    subprocess.run([sys.executable, str(ROOT / "src" / "split.py")], cwd=ROOT,
                   check=True, capture_output=True)
    for n, rows in before.items():
        after = pd.read_csv(SPLITS / f"{n}.csv")["text"].tolist()
        assert after == rows, f"{n} changed when the split was rebuilt at the same seed"
