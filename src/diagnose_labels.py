"""Before spending money: are the 10 teams actually distinguishable?

If a ticket could honestly go to three different teams, no model can be
right, and the whole comparison is measuring label noise instead of method
quality. This checks that, for free, using the arm-1 model.
"""
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
SEED = 42


def fit_predict(train, test, label_col="queue"):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LinearSVC(C=0.5, random_state=SEED)),
    ])
    pipe.fit(train["text"], train[label_col])
    return pipe.predict(test["text"])


def main() -> None:
    train = pd.read_csv(SPLITS / "train.csv")
    test = pd.read_csv(SPLITS / "test.csv")
    labels = sorted(train["queue"].unique())

    pred = fit_predict(train, test)

    # ---- where do the mistakes actually go? ----------------------------
    cm = confusion_matrix(test["queue"], pred, labels=labels)
    print("CONFUSION: rows = true team, cols = predicted. Share of each true team.\n")
    short = {l: l[:18] for l in labels}
    print(" " * 20 + "".join(f"{short[l][:8]:>9}" for l in labels))
    for i, l in enumerate(labels):
        row = cm[i] / max(cm[i].sum(), 1)
        print(f"{short[l]:>19} " + "".join(f"{v:>9.2f}" for v in row))

    # ---- the biggest confusions, named ---------------------------------
    pairs = []
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if i != j and cm[i].sum():
                pairs.append((cm[i][j] / cm[i].sum(), cm[i][j], a, b))
    pairs.sort(reverse=True)
    print("\nTOP 10 CONFUSIONS (share of the true team sent to the wrong one):")
    for share, n, a, b in pairs[:10]:
        print(f"  {share:5.1%}  ({n:4d})  {a}  ->  {b}")

    # ---- does merging the overlapping teams fix it? --------------------
    TECH = {"Technical Support", "Product Support", "IT Support",
            "Service Outages and Maintenance"}
    for name, mapping in [
        ("merge 3 tech teams into one",
         {l: ("Tech (merged)" if l in {"Technical Support", "Product Support", "IT Support"} else l)
          for l in labels}),
        ("merge 4 tech-ish teams into one",
         {l: ("Tech (merged)" if l in TECH else l) for l in labels}),
    ]:
        tr = train.copy(); te = test.copy()
        tr["m"] = tr["queue"].map(mapping); te["m"] = te["queue"].map(mapping)
        p = fit_predict(tr, te, "m")
        acc = accuracy_score(te["m"], p)
        mf1 = f1_score(te["m"], p, average="macro", zero_division=0)
        n_cls = te["m"].nunique()
        base = te["m"].value_counts(normalize=True).max()
        print(f"\n{name}: {n_cls} teams")
        print(f"  accuracy {acc:.3f}  macro-F1 {mf1:.3f}   "
              f"(always-guess-biggest would score {base:.3f})")

    # ---- is there signal anywhere, or is the text just weak? ----------
    print("\nSanity: can the same method predict OTHER columns from the same text?")
    for col in ["type", "priority"]:
        if col not in train.columns:
            continue
        tr = train[train[col].notna()]
        te = test[test[col].notna()]
        p = fit_predict(tr, te, col)
        print(f"  {col:9} ({te[col].nunique()} classes): "
              f"acc {accuracy_score(te[col], p):.3f}  "
              f"macro-F1 {f1_score(te[col], p, average='macro', zero_division=0):.3f}  "
              f"(floor {te[col].value_counts(normalize=True).max():.3f})")

    json.dump({"labels": labels, "confusion": cm.tolist(),
               "top_confusions": [{"share": s, "n": int(n), "true": a, "pred": b}
                                  for s, n, a, b in pairs[:15]]},
              open(ROOT / "results" / "label_diagnosis.json", "w"), indent=2)
    print("\nwritten -> results/label_diagnosis.json")


if __name__ == "__main__":
    main()
