"""Classify a support ticket with the saved model. No GPU, no API key, no network.

    python src/predict.py "my laptop will not boot after the update"
    python src/predict.py --label queue "I was charged twice this month"
    echo "the invoice is wrong" | python src/predict.py
    python src/predict.py --file tickets.txt      # one ticket per line

Prints the label, how long it took, and the runner-up scores. Those scores are
decision margins from a linear SVM, not probabilities: the classifier has no
calibrated notion of confidence, and inventing one would be dishonest. A wide
gap between first and second means the model is unambiguous, nothing more.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import joblib

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ROOT / "model"


def load(label: str):
    path = MODELS / f"ticket_classifier__{label}.joblib"
    if not path.exists():
        raise SystemExit(
            f"No saved model at {path.relative_to(ROOT)}.\n"
            f"Train it first (about four seconds):\n"
            f"    python src/train_classifier.py --label {label}"
        )
    return joblib.load(path)


def margins(pipe, text: str, k: int = 3):
    scores = pipe.decision_function([text])[0]
    classes = pipe.classes_
    if scores.ndim == 0:  # binary case
        scores = [-scores, scores]
    order = sorted(range(len(classes)), key=lambda i: scores[i], reverse=True)
    return [(classes[i], float(scores[i])) for i in order[:k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*", help="the ticket text")
    ap.add_argument("--label", default="type", choices=["type", "queue"],
                    help="'type' is the clean label, 'queue' is the dirty one")
    ap.add_argument("--file", help="a file with one ticket per line")
    ap.add_argument("--quiet", action="store_true", help="print only the label")
    args = ap.parse_args()

    bundle = load(args.label)
    pipe = bundle["pipeline"]

    if args.file:
        lines = [l.strip() for l in pathlib.Path(args.file).read_text().splitlines() if l.strip()]
    elif args.text:
        lines = [" ".join(args.text)]
    elif not sys.stdin.isatty():
        lines = [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
    else:
        raise SystemExit("Give me a ticket: python src/predict.py \"...\"")

    if not lines:
        raise SystemExit("Nothing to classify.")

    if args.quiet:
        for label in pipe.predict(lines):
            print(label)
        return

    if len(lines) > 1:
        t0 = time.perf_counter()
        preds = pipe.predict(lines)
        total_ms = (time.perf_counter() - t0) * 1000
        for text, label in zip(lines, preds):
            print(f"{label:<24} {text[:68]}")
        print(f"\n{len(lines)} tickets in {total_ms:.1f} ms "
              f"({total_ms / len(lines):.2f} ms each)")
        return

    text = lines[0]
    t0 = time.perf_counter()
    label = pipe.predict([text])[0]
    ms = (time.perf_counter() - t0) * 1000

    print(f"\nticket   {text[:100]}{'...' if len(text) > 100 else ''}")
    print(f"label    {label}")
    print(f"took     {ms:.2f} ms on CPU")
    print(f"\nmargins (not probabilities):")
    for name, s in margins(pipe, text):
        bar = "#" * max(0, min(28, int((s + 1.5) * 10)))
        print(f"  {name:<24} {s:+.3f}  {bar}")
    print(f"\ntrained on {bundle['trained_on_rows']:,} tickets, "
          f"predicting {bundle['label_col']!r}")


if __name__ == "__main__":
    main()
