"""Fetch the ticket dataset. Not committed: it is CC BY-NC 4.0, not ours to ship.

Source: https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets
DOI:    10.57967/hf/6184
"""
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main"
FILES = [
    "aa_dataset-tickets-multi-lang-5-2-50-version.csv",   # 28,587 rows - the one we use
    "dataset-tickets-multi-lang-4-20k.csv",               # 20,000 rows - older version
]


def main() -> None:
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    for f in FILES:
        dest = out / f
        if dest.exists():
            print(f"have {f}")
            continue
        print(f"downloading {f} ...")
        urllib.request.urlretrieve(f"{BASE}/{f}", dest)
        print(f"  {dest.stat().st_size/1e6:.1f} MB")
    print("\nnow run:  python src/split.py")


if __name__ == "__main__":
    main()
