"""Train the winning method from arm 1 and save it to a file you can load.

arm1_wordcount.py is the measurement: it compares six configurations and throws
every model away. This is the prototype: it trains the one configuration that
won on validation, saves it, and then checks the saved model reproduces the
score published in the README, so you know the file on disk is the thing that
was measured and not a lookalike.

    python src/train_classifier.py --label type

Takes about four seconds on a laptop CPU. No GPU, no API key, no network.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "model"
SEED = 42

# The configuration that won on the validation split in arm 1, copied exactly.
# Changing anything here means the saved model is no longer the measured one.
WINNER = dict(vectorizer="word_1_2", classifier="linsvc")

# What the README publishes for this method on test_small, per label.
PUBLISHED = {"type": 0.880, "queue": 0.544}


def build() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                  strip_accents=None, lowercase=True)),
        ("clf", LinearSVC(C=0.5, random_state=SEED)),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="type", choices=["type", "queue"],
                    help="'type' is the clean label, 'queue' is the dirty one")
    args = ap.parse_args()
    label = args.label

    if not (SPLITS / "train.csv").exists():
        raise SystemExit(
            "No splits found. The ticket data is CC BY-NC 4.0 and is not shipped\n"
            "with this repository. Run:\n"
            "    python src/download_data.py\n"
            "    python src/split.py"
        )

    train = pd.read_csv(SPLITS / "train.csv").dropna(subset=[label])
    small = pd.read_csv(SPLITS / "test_small.csv").dropna(subset=[label])

    pipe = build()
    t0 = time.perf_counter()
    pipe.fit(train["text"], train[label])
    train_secs = time.perf_counter() - t0

    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"ticket_classifier__{label}.joblib"
    joblib.dump({"pipeline": pipe, "label_col": label, "seed": SEED,
                 "trained_on_rows": int(len(train)),
                 "classes": sorted(pipe.classes_.tolist())}, path, compress=3)

    # Load the file back and grade it, so the check is on the saved artifact.
    saved = joblib.load(path)["pipeline"]
    pred = saved.predict(small["text"])
    got = f1_score(small[label], pred, average="macro", zero_division=0)
    acc = accuracy_score(small[label], pred)

    sample = small["text"].head(200).tolist()
    t0 = time.perf_counter()
    for s in sample:
        saved.predict([s])
    ms = (time.perf_counter() - t0) / len(sample) * 1000

    size_mb = path.stat().st_size / 1e6
    print(f"label            {label} ({len(saved.classes_)} classes)")
    print(f"trained on       {len(train):,} tickets in {train_secs:.1f}s on CPU")
    print(f"saved            {path.relative_to(ROOT)}  ({size_mb:.1f} MB)")
    print(f"reloaded score   acc {acc:.3f}  macro-F1 {got:.4f}")
    print(f"published        macro-F1 {PUBLISHED[label]:.3f}")
    print(f"latency          {ms:.2f} ms per ticket, one at a time")

    drift = abs(got - PUBLISHED[label])
    if drift > 0.005:
        raise SystemExit(
            f"\nFAIL: the saved model scores {got:.4f}, which is {drift:.4f} away "
            f"from the published {PUBLISHED[label]:.3f}.\nThe artifact does not match "
            "the measurement. Do not ship it."
        )
    print(f"\nOK: matches the published figure to within {drift:.4f}.")
    print(f"Try it:  python src/predict.py --label {label} "
          '"my laptop will not boot after the update"')


if __name__ == "__main__":
    main()
