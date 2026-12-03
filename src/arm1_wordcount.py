"""Arm 1: no AI at all. Count words, fit a shallow classifier.

Two things are measured here:
  * the DUMB FLOOR - always guess the biggest class. Anything that cannot
    beat this has learned nothing.
  * TF-IDF + a linear model - the method everyone skips when they publish
    "my fine-tune beat the frontier model".

Settings are chosen on the validation split, then reported once on test.
"""
import argparse
import json
import pathlib
import time

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
SEED = 42


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{name}.csv")


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="queue",
                    help="which column to predict: 'queue' (dirty) or 'type' (clean)")
    args_cli = ap.parse_args()
    LABEL = args_cli.label

    train, val, test, small = load("train"), load("val"), load("test"), load("test_small")
    for d in (train, val, test, small):
        d.dropna(subset=[LABEL], inplace=True)
    print(f"predicting {LABEL!r}: {sorted(train[LABEL].unique())}")
    print(f"train {len(train)} | val {len(val)} | test {len(test)} | test_small {len(small)}")

    results = {"seed": SEED, "label_col": LABEL, "arms": {}}

    # ---- the dumb floor -------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(train["text"], train[LABEL])
    results["arms"]["majority_guess"] = {
        "description": "always answer the most common label",
        "test": score(test[LABEL], dummy.predict(test["text"])),
        "test_small": score(small[LABEL], dummy.predict(small["text"])),
    }
    d = results["arms"]["majority_guess"]["test"]
    print(f"\nDUMB FLOOR          acc {d['accuracy']:.3f}  macro-F1 {d['macro_f1']:.3f}")

    # ---- pick settings on validation ------------------------------------
    candidates = {
        "word_1_2": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                    strip_accents=None, lowercase=True),
        "word_1_2_char": TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                         analyzer="word"),
        "char_3_5": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                    sublinear_tf=True),
    }
    models = {
        "logreg": LogisticRegression(max_iter=2000, C=4.0, random_state=SEED),
        "linsvc": LinearSVC(C=0.5, random_state=SEED),
    }

    print("\ntuning on validation (not test):")
    best, best_f1 = None, -1.0
    for vname, vec in candidates.items():
        for mname, clf in models.items():
            pipe = Pipeline([("tfidf", vec), ("clf", clf)])
            pipe.fit(train["text"], train[LABEL])
            f1 = f1_score(val[LABEL], pipe.predict(val["text"]),
                          average="macro", zero_division=0)
            print(f"  {vname:14} + {mname:7} -> val macro-F1 {f1:.4f}")
            if f1 > best_f1:
                best, best_f1 = (vname, mname), f1
    print(f"  chosen: {best[0]} + {best[1]}")

    # ---- refit the winner, time it, report on test ----------------------
    pipe = Pipeline([("tfidf", candidates[best[0]]), ("clf", models[best[1]])])
    t0 = time.perf_counter()
    pipe.fit(train["text"], train[LABEL])
    train_secs = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_test = pipe.predict(test["text"])
    batch_secs = time.perf_counter() - t0

    # one-at-a-time latency: what a live product actually pays per ticket
    sample = test["text"].head(200).tolist()
    t0 = time.perf_counter()
    for s in sample:
        pipe.predict([s])
    single_ms = (time.perf_counter() - t0) / len(sample) * 1000

    results["arms"]["tfidf"] = {
        "description": f"TF-IDF {best[0]} + {best[1]}, no AI model",
        "chosen_on_validation": {"vectorizer": best[0], "classifier": best[1],
                                 "val_macro_f1": float(best_f1)},
        "train_seconds": round(train_secs, 2),
        "predict_batch_seconds_for_test": round(batch_secs, 3),
        "predict_ms_per_ticket_one_at_a_time": round(single_ms, 2),
        "test": score(test[LABEL], pred_test),
        "test_small": score(small[LABEL], pipe.predict(small["text"])),
        "per_class_test": classification_report(
            test[LABEL], pred_test, output_dict=True, zero_division=0
        ),
    }

    a = results["arms"]["tfidf"]
    print(f"\nWORD COUNTING       acc {a['test']['accuracy']:.3f}  "
          f"macro-F1 {a['test']['macro_f1']:.3f}")
    print(f"  trained in {train_secs:.1f}s on your laptop, "
          f"{single_ms:.2f} ms per ticket, $0 to run")

    # per-language, because the data is English + German
    results["arms"]["tfidf"]["by_language"] = {}
    for lang in sorted(test["language"].dropna().unique()):
        m = test["language"] == lang
        s = score(test.loc[m, LABEL], pred_test[m.to_numpy()])
        results["arms"]["tfidf"]["by_language"][lang] = s
        print(f"  {lang}: acc {s['accuracy']:.3f}  macro-F1 {s['macro_f1']:.3f}")

    out = ROOT / "results" / f"arm1_wordcount__{LABEL}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
