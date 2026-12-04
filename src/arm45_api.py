"""Arms 4 and 5: a hosted frontier model, asked plainly and asked properly.

The key is read from the ANTHROPIC_API_KEY environment variable, or from a
.env file beside this repository (which is gitignored). It is never printed,
logged, or written to any result file.

Two prompt styles:
  plain    - the task, the list of valid answers, the ticket. Nothing else.
  examples - the same, plus worked examples drawn ONLY from the training split,
             marked for prompt caching so the repeated block is not re-charged
             at full price on every call.

Token usage is taken from the API response, so the cost in the result file is
measured, not estimated.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
SEED = 42

# Published prices, USD per million tokens, from
# https://platform.claude.com/docs/en/about-claude/pricing (read 3 Dec 2026).
# Turning thinking off is spelled DIFFERENTLY on each model in the same
# generation, and on Opus it cannot be turned off at all, only turned down.
# Verified against the live API on 3 Dec 2026 - the error messages are the source.
THINKING_OFF = {
    "claude-haiku-5-5":  {"thinking": {"type": "disabled"}},
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}},
    "claude-opus-5-5":   {"thinking": {"type": "adaptive"},
                          "output_config": {"effort": "low"}},
}

PRICES = {
    "claude-haiku-5-5":  {"in": 0.10, "cache_write": 0.125, "cache_read": 0.01, "out": 0.50},
    "claude-sonnet-5-5": {"in": 2.00, "cache_write": 2.50,  "cache_read": 0.10, "out": 10.00},
    "claude-opus-5-5":   {"in": 4.00, "cache_write": 5.00,  "cache_read": 0.20, "out": 20.00},
}


def get_key() -> str:
    k = os.environ.get("ANTHROPIC_API_KEY")
    if k:
        return k.strip()
    # Fall back to a .env file: ANTHROPIC_ENV_FILE if set, else one beside the
    # repository root. Deliberately not a hardcoded personal path.
    override = os.environ.get("ANTHROPIC_ENV_FILE")
    env = pathlib.Path(override) if override else pathlib.Path(__file__).resolve().parent.parent / ".env"
    if env.exists():
        m = re.search(r"^\s*ANTHROPIC_API_KEY\s*=\s*(.+?)\s*$", env.read_text(), re.M)
        if m:
            return m.group(1).strip().strip('"').strip("'")
    raise SystemExit(
        "No ANTHROPIC_API_KEY found. Set the environment variable, or put it in a "
        ".env file at the repository root, or point ANTHROPIC_ENV_FILE at one."
    )


def build_system(labels: list[str], examples: list[tuple[str, str]] | None) -> list[dict]:
    opts = "\n".join(f"- {l}" for l in labels)
    head = (
        "You classify customer support tickets.\n"
        f"Answer with exactly one of these labels and nothing else:\n{opts}\n"
        "Output only the label. No explanation, no punctuation, no quotes."
    )
    if not examples:
        return [{"type": "text", "text": head}]
    shown = "\n\n".join(
        f"<ticket>\n{t.strip()[:700]}\n</ticket>\n<answer>{lab}</answer>"
        for t, lab in examples
    )
    return [{
        "type": "text",
        "text": f"{head}\n\nWorked examples:\n\n{shown}",
        # the block is identical on every call, so cache it
        "cache_control": {"type": "ephemeral"},
    }]


def pick_examples(train: pd.DataFrame, label_col: str, per_class: int) -> list[tuple[str, str]]:
    rng = random.Random(SEED)
    out: list[tuple[str, str]] = []
    for lab in sorted(train[label_col].unique()):
        pool = train.loc[train[label_col] == lab, "text"].tolist()
        for t in rng.sample(pool, min(per_class, len(pool))):
            out.append((t, lab))
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, choices=["type", "queue"])
    ap.add_argument("--model", required=True, choices=sorted(PRICES))
    ap.add_argument("--style", required=True, choices=["plain", "examples"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--per-class-examples", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--latency-sample", type=int, default=40)
    a = ap.parse_args()

    import anthropic

    client = anthropic.Anthropic(api_key=get_key(), max_retries=6)

    train = pd.read_csv(SPLITS / "train.csv").dropna(subset=[a.label])
    small = pd.read_csv(SPLITS / "test_small.csv").dropna(subset=[a.label]).head(a.n)
    labels = sorted(train[a.label].unique().tolist())
    majority = train[a.label].value_counts().idxmax()

    examples = pick_examples(train, a.label, a.per_class_examples) if a.style == "examples" else None
    system = build_system(labels, examples)

    print(f"model {a.model} | label {a.label} | style {a.style} | n {len(small)}")
    print(f"labels: {labels}")
    if examples:
        print(f"examples in prompt: {len(examples)} ({a.per_class_examples} per label)")

    lock = threading.Lock()
    usage = {"in": 0, "out": 0, "cache_write": 0, "cache_read": 0}
    preds: list[str | None] = [None] * len(small)
    invalid = 0
    errors = 0

    def normalise(raw: str) -> tuple[str, bool]:
        s = raw.strip().strip('".\n ').strip()
        for l in labels:
            if s.lower() == l.lower():
                return l, True
        for l in labels:
            if l.lower() in s.lower():
                return l, True
        return majority, False

    def one(i: int, text: str) -> None:
        nonlocal invalid, errors
        try:
            r = client.messages.create(
                model=a.model,
                max_tokens=16,
                system=system,
                messages=[{"role": "user", "content": text[:6000]}],
                **THINKING_OFF[a.model],
            )
            said = next((b.text for b in r.content
                         if getattr(b, "type", None) == "text"), "")
            lab, ok = normalise(said)
            u = r.usage
            with lock:
                preds[i] = lab
                if not ok:
                    invalid += 1
                usage["in"] += u.input_tokens
                usage["out"] += u.output_tokens
                usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
                usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        except Exception as e:                      # noqa: BLE001
            with lock:
                errors += 1
                preds[i] = majority
            if errors <= 3:
                print(f"  error on row {i}: {type(e).__name__}: {str(e)[:120]}")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, t in enumerate(small["text"].tolist()):
            ex.submit(one, i, t)
    wall = time.perf_counter() - t0

    # Serial latency on a small sample: what one ticket actually costs in time.
    lat = []
    for t in small["text"].head(a.latency_sample).tolist():
        s = time.perf_counter()
        try:
            client.messages.create(model=a.model, max_tokens=16, system=system,
                                   messages=[{"role": "user", "content": t[:6000]}],
                                   **THINKING_OFF[a.model])
            lat.append((time.perf_counter() - s) * 1000)
        except Exception:                           # noqa: BLE001
            pass
    lat.sort()

    p = PRICES[a.model]
    cost = (usage["in"] / 1e6 * p["in"] + usage["out"] / 1e6 * p["out"]
            + usage["cache_write"] / 1e6 * p["cache_write"]
            + usage["cache_read"] / 1e6 * p["cache_read"])

    y = small[a.label].tolist()
    res = {
        "arm": f"frontier_{a.style}",
        "model": a.model,
        "label_col": a.label,
        "n": len(small),
        "temperature": "not set - deprecated on Claude 5.x models, so these "
                       "runs cannot be made deterministic; see notes",
        "thinking_setting": THINKING_OFF[a.model],
        "thinking_note": ("Spelled differently per model. Haiku accepts 'disabled'; "
                          "Sonnet requires 'between_tools'; Opus accepts neither and "
                          "must use adaptive + effort, so on Opus thinking cannot be "
                          "switched off, only turned down."),
        "examples_in_prompt": len(examples) if examples else 0,
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, preds, average="weighted", zero_division=0)),
        "invalid_outputs": invalid,
        "invalid_rate": round(invalid / len(small), 4),
        "api_errors": errors,
        "wall_seconds_concurrent": round(wall, 1),
        "workers": a.workers,
        "tickets_per_second_concurrent": round(len(small) / wall, 2),
        "latency_ms_serial": {
            "n": len(lat),
            "median": round(lat[len(lat) // 2], 1) if lat else None,
            "p90": round(lat[int(len(lat) * 0.9)], 1) if lat else None,
        },
        "tokens": usage,
        "prices_usd_per_mtok": p,
        "cost_usd_measured": round(cost, 4),
        "cost_usd_per_1000_tickets": round(cost / len(small) * 1000, 4),
        "per_class": classification_report(y, preds, output_dict=True, zero_division=0),
    }

    out = ROOT / "results" / f"arm45__{a.style}__{a.model}__{a.label}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\naccuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}  "
          f"invalid {invalid}  errors {errors}")
    print(f"cost ${cost:.4f} for {len(small)} tickets "
          f"(${res['cost_usd_per_1000_tickets']:.4f} per 1,000)")
    print(f"median latency {res['latency_ms_serial']['median']} ms")
    print(f"written -> {out.name}")


if __name__ == "__main__":
    main()
