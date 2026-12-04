"""The centrepiece: at what volume does each option become the cheapest way
to hit a given accuracy bar?

The shape of the economics, which is the whole point:

  word counting   runs on a CPU you already own. Marginal cost ~= 0.
  self-hosted     you rent a GPU BY THE HOUR, whether tickets arrive or not.
                  Cost is close to FIXED; capacity is throughput x hours.
  hosted API      you pay PER TICKET. Cost is purely VARIABLE, zero when idle.

So a fixed cost and a variable cost cross at exactly one volume:

      monthly_volume* = (gpu_hourly x hours_per_month) / api_cost_per_ticket

Below it, renting the API is cheaper. Above it, owning the GPU is cheaper.
Everyone quotes a break-even number. Nobody shows the arithmetic, and nobody
includes the free option in the comparison.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"

HOURS_PER_MONTH = 730  # 24/7. A latency-sensitive service cannot scale to zero.

# Published on-demand list prices, USD per GPU-hour.
# Renting a GPU is priced by the hour. Four named SKUs were quoted here from
# memory; only one of them could be verified against a primary source, so the
# table now sweeps a range of hourly rates instead and the reader substitutes
# whatever they actually pay. The crossover volume is linear in this number,
# so the sweep carries strictly more information than four guesses did.
#
# Verified anchor: NVIDIA T4, 1 GPU, Compute Engine on-demand, $0.35 per hour,
# from Google Cloud's own GPU pricing page, read 3 December 2026. Spot rates
# float and are deliberately not quoted.
GPU_PRICES = {
    "$0.20/hr": 0.20,
    "$0.35/hr (verified, T4 on-demand)": 0.35,
    "$0.70/hr": 0.70,
    "$1.00/hr": 1.00,
}
GPU_SOURCE = ("Swept across hourly rates; crossover volume is linear in the rate. "
              "Verified anchor: NVIDIA T4, Compute Engine on-demand, $0.35/GPU/hour, "
              "https://cloud.google.com/products/compute/gpus-pricing, read 2026-12-03.")


def load_all() -> dict:
    out: dict[str, list[dict]] = {"laptop": [], "self_hosted": [], "api": []}
    for f in sorted(RES.glob("arm1_wordcount__*.json")):
        d = json.loads(f.read_text())
        # older result files predate the label_col field; the filename is authoritative
        lbl = d.get("label_col") or f.stem.split("__")[-1]
        a = d["arms"]["tfidf"]
        out["laptop"].append({
            "method": "word counting (TF-IDF + linear)",
            "label": lbl,
            "accuracy": a["test_small"]["accuracy"],
            "macro_f1": a["test_small"]["macro_f1"],
            "accuracy_full_test": a["test"]["accuracy"],
            "macro_f1_full_test": a["test"]["macro_f1"],
            "latency_ms": a["predict_ms_per_ticket_one_at_a_time"],
            "train_seconds": a["train_seconds"],
            "cost_per_1000": 0.0,
            "cost_kind": "free (CPU you already own)",
        })
        out["laptop"].append({
            "method": "always guess the biggest label",
            "label": lbl,
            "accuracy": d["arms"]["majority_guess"]["test_small"]["accuracy"],
            "macro_f1": d["arms"]["majority_guess"]["test_small"]["macro_f1"],
            "latency_ms": 0.0, "train_seconds": 0.0,
            "cost_per_1000": 0.0, "cost_kind": "free (the floor)",
        })

    for pat, name in [("arm2_small_text_sorter__*.json", "small text sorter (fine-tuned)"),
                      ("arm3_small_ai_you_trained__*.json", "small AI (fine-tuned, LoRA)")]:
        for f in sorted(RES.glob(pat)):
            d = json.loads(f.read_text())
            # The encoder was run twice at the same seed and both runs are kept,
            # because the README's reproducibility limitation cites both. Label
            # them apart so the table does not show two identical-looking rows.
            suffix = f" run {d['run']}" if d.get("run") else ""
            out["self_hosted"].append({
                "method": name + suffix, "label": d["label_col"], "model": d["model"],
                "accuracy": d["test_small"]["accuracy"],
                "macro_f1": d["test_small"]["macro_f1"],
                "accuracy_full_test": d["test"]["accuracy"],
                "macro_f1_full_test": d["test"]["macro_f1"],
                "latency_ms": d.get("predict_ms_per_ticket_one_at_a_time"),
                "tickets_per_second": d["test"]["tickets_per_second"],
                "train_seconds": d["train_seconds"],
                "gpu": d.get("gpu"),
                "invalid_rate": d["test"].get("invalid_rate"),
            })

    for f in sorted(RES.glob("arm45__*.json")):
        d = json.loads(f.read_text())
        out["api"].append({
            "method": f"{d['model']} ({d['arm'].replace('frontier_', '')})",
            "label": d["label_col"], "model": d["model"],
            "style": d["arm"].replace("frontier_", ""),
            "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
            "latency_ms": d["latency_ms_serial"]["median"],
            "cost_per_1000": d["cost_usd_per_1000_tickets"],
            "cost_kind": "per ticket (zero when idle)",
            "invalid_rate": d["invalid_rate"],
            "api_errors": d["api_errors"],
        })
    return out


def crossover_volume(gpu_hourly: float, api_cost_per_1000: float) -> float | None:
    """Monthly tickets at which renting a GPU 24/7 becomes cheaper than the API."""
    if api_cost_per_1000 <= 0:
        return None
    monthly_gpu = gpu_hourly * HOURS_PER_MONTH
    return monthly_gpu / (api_cost_per_1000 / 1000)


def capacity_per_month(tickets_per_second: float) -> float:
    return tickets_per_second * 3600 * HOURS_PER_MONTH


def main() -> None:
    data = load_all()
    label_set = sorted({r["label"] for group in data.values() for r in group})

    report: dict = {"hours_per_month": HOURS_PER_MONTH,
                    "gpu_prices_usd_per_hour": GPU_PRICES,
                    "gpu_price_source": GPU_SOURCE,
                    "by_label": {}}

    for label in label_set:
        print("=" * 78)
        print(f"LABEL: {label}")
        print("=" * 78)
        rows = []
        for group in ("laptop", "self_hosted", "api"):
            rows += [r for r in data[group] if r["label"] == label]
        rows.sort(key=lambda r: -r["macro_f1"])

        print(f"{'method':<44}{'acc':>7}{'macroF1':>9}{'ms':>8}{'$/1k':>9}")
        for r in rows:
            c = r.get("cost_per_1000")
            cs = "free" if c == 0 else (f"{c:.4f}" if c is not None else "GPU/hr")
            ms = r.get("latency_ms")
            print(f"{r['method']:<44}{r['accuracy']:>7.3f}{r['macro_f1']:>9.3f}"
                  f"{(f'{ms:.1f}' if ms else '-'):>8}{cs:>9}")

        # --- the crossover table -----------------------------------------
        api_rows = [r for r in data["api"] if r["label"] == label]
        if api_rows:
            print(f"\nCROSSOVER: monthly tickets at which renting a GPU 24/7 "
                  f"({HOURS_PER_MONTH} h) beats paying per call")
            print(f"{'hosted option':<40}{'$/1k':>9}   " +
                  "".join(f"{g.split(' (')[0]:>12}" for g in GPU_PRICES))
            for r in sorted(api_rows, key=lambda x: x["cost_per_1000"]):
                cells = []
                for g, hourly in GPU_PRICES.items():
                    v = crossover_volume(hourly, r["cost_per_1000"])
                    cells.append(f"{v/1e6:>11.1f}M" if v and v >= 1e6
                                 else (f"{v/1e3:>11.0f}k" if v else f"{'-':>12}"))
                print(f"{r['method']:<40}{r['cost_per_1000']:>9.4f}   " + "".join(cells))

        # --- capacity check ------------------------------------------------
        sh = [r for r in data["self_hosted"] if r["label"] == label]
        if sh:
            print("\nCAPACITY: can one GPU even handle that volume?")
            for r in sh:
                cap = capacity_per_month(r["tickets_per_second"])
                print(f"  {r['method']:<38}{r['tickets_per_second']:>8.1f}/sec  "
                      f"-> {cap/1e6:>7.1f}M tickets/month on one GPU")

        report["by_label"][label] = {
            "rows": rows,
            "crossovers": {
                r["method"]: {g: crossover_volume(h, r["cost_per_1000"])
                              for g, h in GPU_PRICES.items()}
                for r in api_rows
            },
        }
        print()

    (RES / "crossover.json").write_text(json.dumps(report, indent=2, default=str))
    print("written -> results/crossover.json")


if __name__ == "__main__":
    main()
