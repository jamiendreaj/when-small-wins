"""The ticket classifier as an HTTP service, instrumented so it can be measured.

The study this repository publishes ends at arithmetic: it says self-hosting
pays above roughly 10.1 million tickets a month at $0.35 per GPU hour. That
number assumes a GPU rented by the hour whether traffic arrives or not.

This model is 3 MB and answers on a CPU in about two milliseconds, so it can run
on a platform that scales to zero and bills per request. That is a different cost
structure, and the point of this service is to find out how different, from a
real bill rather than from a formula.

So everything here exists to be measured: cold starts are counted separately,
latency is recorded as a histogram rather than an average, and the number of
tickets served is a counter you can divide a monthly invoice by.
"""
from __future__ import annotations

import logging
import os
import pathlib
import sys
import time

MODEL_DIR = pathlib.Path(os.environ.get("MODEL_DIR", "/app/model"))
LABEL = os.environ.get("LABEL_COL", "type")

# Measured before anything heavy is imported, so the cold-start figure includes
# loading scikit-learn and the model rather than just the web framework.
_PROCESS_START = time.perf_counter()

import joblib  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import PlainTextResponse  # noqa: E402
from prometheus_client import (  # noqa: E402
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format='{"severity":"%(levelname)s","message":"%(message)s"}',
    stream=sys.stdout,
)
log = logging.getLogger("classifier")

# ---------------------------------------------------------------- metrics
TICKETS = Counter(
    "tickets_classified_total",
    "Tickets classified. Divide a monthly bill by this to get cost per ticket.",
    ["label_col"],
)
LATENCY = Histogram(
    "classify_duration_seconds",
    "Time spent inside the model, excluding HTTP overhead.",
    # This model answers in about 2 ms, so the default buckets would put every
    # request in the first one and tell us nothing.
    buckets=(0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.25, 1.0),
)
REQUEST_LATENCY = Histogram(
    "request_duration_seconds",
    "Whole request, so the gap against classify_duration is the overhead.",
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0, 5.0),
)
COLD_STARTS = Counter(
    "cold_starts_total",
    "Process starts. On a scale-to-zero platform this is what idle traffic costs.",
)
COLD_START_SECONDS = Gauge(
    "cold_start_duration_seconds",
    "How long this instance took to become ready, model load included.",
)
ERRORS = Counter("classify_errors_total", "Rejected or failed requests.", ["kind"])

# ---------------------------------------------------------------- model
_path = MODEL_DIR / f"ticket_classifier__{LABEL}.joblib"
if not _path.exists():
    raise SystemExit(
        f"No model at {_path}. Build it first with:\n"
        f"    python src/train_classifier.py --label {LABEL}\n"
        "The model is derived from CC BY-NC data and is deliberately not "
        "committed, so it is baked into the image at build time instead."
    )
_bundle = joblib.load(_path)
PIPE = _bundle["pipeline"]
CLASSES = sorted(PIPE.classes_.tolist())

# One throwaway prediction before declaring readiness. Without it the FIRST
# real request pays for scikit-learn's lazy internals, which measured 54 ms
# against 0.4 ms once warm. On a platform that scales to zero that penalty is
# not a one-off: it lands on a real user every time an instance starts, and it
# would quietly inflate the latency this study is trying to measure.
PIPE.predict(["warmup: the vpn keeps dropping every ten minutes"])

READY_AFTER = time.perf_counter() - _PROCESS_START
COLD_STARTS.inc()
COLD_START_SECONDS.set(READY_AFTER)
log.info(
    "ready in %.3fs, label=%s, classes=%d, trained on %s tickets",
    READY_AFTER, LABEL, len(CLASSES), f"{_bundle['trained_on_rows']:,}",
)

app = FastAPI(
    title="when-small-wins classifier",
    description=(
        "Routes a support ticket. Free word counting, measured against three "
        "frontier models in this repository's study."
    ),
    version="1.0.0",
)


class Ticket(BaseModel):
    text: str = Field(..., min_length=1, max_length=20_000)


class Batch(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=1_000)


@app.get("/health")
def health() -> dict:
    """Cloud Run's startup probe. Cheap on purpose: it must not load anything,
    or the probe becomes part of what you are trying to measure."""
    return {"ok": True, "label": LABEL, "classes": len(CLASSES),
            "cold_start_seconds": round(READY_AFTER, 3)}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return generate_latest().decode()


@app.post("/predict")
def predict(ticket: Ticket) -> dict:
    started = time.perf_counter()
    try:
        with LATENCY.time():
            label = PIPE.predict([ticket.text])[0]
    except Exception as exc:                      # pragma: no cover
        ERRORS.labels(kind="model").inc()
        log.exception("prediction failed")
        raise HTTPException(status_code=500, detail="classification failed") from exc
    TICKETS.labels(label_col=LABEL).inc()
    elapsed = time.perf_counter() - started
    REQUEST_LATENCY.observe(elapsed)
    return {"label": str(label), "label_col": LABEL,
            "took_ms": round(elapsed * 1000, 3)}


@app.post("/predict/batch")
def predict_batch(batch: Batch) -> dict:
    """Batching is where this model is absurdly cheap: one call amortises the
    HTTP overhead across up to a thousand tickets, and the model itself is
    vectorised, so throughput is far higher than one-at-a-time latency suggests.
    """
    started = time.perf_counter()
    try:
        with LATENCY.time():
            labels = PIPE.predict(batch.texts)
    except Exception as exc:                      # pragma: no cover
        ERRORS.labels(kind="model").inc()
        log.exception("batch prediction failed")
        raise HTTPException(status_code=500, detail="classification failed") from exc
    TICKETS.labels(label_col=LABEL).inc(len(batch.texts))
    elapsed = time.perf_counter() - started
    REQUEST_LATENCY.observe(elapsed)
    return {
        "labels": [str(x) for x in labels],
        "n": len(batch.texts),
        "took_ms": round(elapsed * 1000, 3),
        "ms_per_ticket": round(elapsed * 1000 / len(batch.texts), 4),
    }
