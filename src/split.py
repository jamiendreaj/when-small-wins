"""Make one fixed train/val/test split that EVERY arm must use.

Why this file exists: if each method is tested on different tickets, the
numbers cannot be compared. The split is written to disk once, seeded, and
never regenerated. Every arm loads these files.
"""
import json
import pathlib

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"
OUT = ROOT / "data" / "splits"
SEED = 42

# The expensive arms (frontier API) run on a smaller slice so the bill stays
# sane. Every arm also reports on this same slice, so the head-to-head is
# apples to apples.
SMALL_N = 1000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW, low_memory=False)
    before = len(df)

    # Text available at routing time: what the customer wrote. Nothing else.
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["text"] = (df["subject"].str.strip() + "\n\n" + df["body"].str.strip()).str.strip()

    df = df[df["queue"].notna()]
    df = df[df["text"].str.len() >= 10]
    df = df[["text", "queue", "language", "priority", "type"]].reset_index(drop=True)

    print(f"rows: {before} -> {len(df)} after dropping missing label / tiny text")

    # Stratified so the lopsided classes appear in the same proportion everywhere.
    train, rest = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["queue"]
    )
    val, test = train_test_split(
        rest, test_size=(2 / 3), random_state=SEED, stratify=rest["queue"]
    )

    test_small, _ = train_test_split(
        test, train_size=SMALL_N, random_state=SEED, stratify=test["queue"]
    )

    for name, part in [
        ("train", train),
        ("val", val),
        ("test", test),
        ("test_small", test_small),
    ]:
        part.reset_index(drop=True).to_csv(OUT / f"{name}.csv", index=False)
        print(f"  {name:11} {len(part):6} rows")

    meta = {
        "source_csv": RAW.name,
        "source_rows": int(before),
        "rows_after_clean": int(len(df)),
        "seed": SEED,
        "sizes": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
            "test_small": int(len(test_small)),
        },
        "classes": sorted(df["queue"].unique().tolist()),
        "class_counts_full": df["queue"].value_counts().to_dict(),
        "languages": df["language"].value_counts().to_dict(),
        "majority_class": df["queue"].value_counts().idxmax(),
        "majority_share": float(df["queue"].value_counts(normalize=True).max()),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nmajority class {meta['majority_class']!r} = {meta['majority_share']:.1%} of data")
    print("  (so always guessing it scores that on accuracy, and ~0.05 macro-F1)")


if __name__ == "__main__":
    main()
