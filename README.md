# when-small-wins

[![tests](https://github.com/jamiendreaj/when-small-wins/actions/workflows/tests.yml/badge.svg)](https://github.com/jamiendreaj/when-small-wins/actions/workflows/tests.yml)

Everyone publishes *"my small fine-tuned model matched the big expensive one,
for a fraction of the cost."* Nobody publishes where that stops being true.

This measures it. One task, one frozen test set, every rung of the ladder, and
every cost read off the actual bill rather than estimated.

**The result was not the one expected.** On this task the ladder runs the wrong
way: each rung costs more than the one above it and scores worse. Free word
counting on a six-year-old laptop beat a fine-tuned transformer on a rented GPU,
and beat every hosted frontier model, on both labels.

## The headline

Macro-F1 on a held-out, stratified 1,000-ticket test set. Every method is graded
on the identical rows. Cost is per 1,000 tickets, measured from token counts
returned by the API and multiplied by published list prices. Latency is the
median of serial, one-ticket-at-a-time calls, which is what a live product pays.

### The clean label (`type`, 4 classes)

| method | accuracy | macro-F1 | latency | cost / 1k |
|---|---|---|---|---|
| **word counting (TF-IDF + linear SVC), laptop CPU** | 0.874 | **0.880** | **2.4 ms** | **nothing** |
| fine-tuned encoder (XLM-RoBERTa-base, 278M), Tesla T4 | 0.842 | 0.856 | 16.6 ms | GPU by the hour |
| Sonnet, few-shot | 0.748 | 0.769 | 715 ms | $0.5296 |
| Haiku, few-shot | 0.724 | 0.729 | 723 ms | $0.0335 |
| Opus, few-shot | 0.745 | 0.726 | 800 ms | $1.0852 |
| Sonnet, plain prompt | 0.751 | 0.724 | 612 ms | $0.5042 |
| Opus, plain prompt | 0.728 | 0.661 | 644 ms | $1.0328 |
| Haiku, plain prompt | 0.676 | 0.627 | 514 ms | $0.0252 |
| Qwen2.5-1.5B **untrained**, just prompted, Tesla T4 | 0.478 | 0.366 | 88 ms | GPU by the hour |
| always guess the largest class | 0.395 | 0.142 | - | nothing |

Word counting trains in **4 seconds** on a laptop CPU. The encoder took **19
minutes** on a rented T4 to land **1.9 to 2.4 macro-F1 points lower** — the range
is two runs at the same seed, 0.861 and 0.856, and the table reports the lower
one. The most expensive hosted model costs **$1.09 per thousand** to score 15
points lower than free.

### The dirty label (`queue`, 10 classes)

| method | accuracy | macro-F1 | latency | cost / 1k |
|---|---|---|---|---|
| **word counting, laptop CPU** | 0.572 | **0.544** | **1.3 ms** | **nothing** |
| Sonnet, few-shot | 0.304 | 0.235 | 703 ms | $0.8147 |
| Haiku, few-shot | 0.286 | 0.223 | 685 ms | $0.0579 |
| Opus, few-shot | 0.354 | 0.211 | 753 ms | $1.6298 |
| Sonnet, plain prompt | 0.291 | 0.208 | 616 ms | $0.6785 |
| Haiku, plain prompt | 0.263 | 0.207 | 693 ms | $0.0339 |
| Opus, plain prompt | 0.337 | 0.188 | 656 ms | $1.4074 |
| always guess the largest class | 0.293 | 0.045 | - | nothing |

Here the free method wins by more than **double**.

## Why free wins, and what it actually means

The prediction written down before these runs was that on the dirty label every
method would collapse to the same poor score, because no method can learn labels
that are not real. **That prediction was wrong**, and being wrong is the
interesting part.

Word counting fits **20,010 of this company's own labelled tickets**. It does not
need the labels to be sensible. It learns the filing habits as they are,
arbitrary ones included, because an arbitrary habit applied consistently is just
another pattern. The frontier model sees at most twenty examples and otherwise
brings general judgment about where a ticket belongs. When the filing system is
not sensible, that judgment is punished. The expensive model is marked wrong for
being right.

> Noise is learnable. A weak method trained on your history beats a strong one
> that was not, because nothing is cleverer about your quirks than your own past.

This is the opposite of the usual framing, where the small model is a cheap
approximation of the big one. Here the small model has access to something the
big one does not: **the specific, unreasoning, institutional habits of this
organisation.** That is not a quality the frontier model lacks through weakness.
It is a quality it lacks through not having been shown them.

## The reliability finding the price list does not show

Every arm was asked to reply with exactly one label and nothing else. Outputs
that were not a valid label, counted out of 1,000:

| model | `type` plain | `type` few-shot | `queue` plain | `queue` few-shot |
|---|---|---|---|---|
| Haiku | 0 | 0 | 4 | 0 |
| Sonnet | 0 | 0 | 0 | 0 |
| **Opus** | **90** | **113** | **345** | **71** |

On one run, **a third of the most expensive model's answers were unusable.**

The cause is structural rather than random. Extended thinking cannot be disabled
on Opus, only turned down (`{"type": "adaptive"}` plus `output_config.effort`),
while Haiku accepts `{"type": "disabled"}` and Sonnet accepts
`{"type": "between_tools"}`. Left thinking, the model reasons aloud where one
word was requested. The most expensive option therefore carries a reliability
floor as well as a cost floor, and neither appears on a pricing page.

## The crossover

Self-hosting rents a GPU by the hour whether tickets arrive or not. A hosted API
charges per ticket and nothing when idle. Fixed cost and variable cost cross at
exactly one volume:

```
monthly_tickets* = (gpu_hourly * 730) / (api_cost_per_1000 / 1000)
```

Crossover volume is linear in the GPU hourly rate, so the rate has to be stated
with the number. At the one rate verified against a primary source, **$0.35 per
hour** (NVIDIA T4, on-demand, Compute Engine, read 3 December 2026): against the
cheapest hosted model self-hosting needs roughly **10.1 million tickets a month**
before it pays, and against the most expensive about **235,000**. At $1.00 per
hour those become 29.0 million and 673,000. Full sweep in
`results/crossover.json`.

One T4 running the fine-tuned encoder serves 425 tickets a second, about 1.1
billion a month, so throughput is never what decides this. The practical saving
is not *"train your own."* It is *"stop paying frontier prices for a job that a
four-second laptop model does better."*

## Run the winning model yourself

The study above measures methods and throws every model away. This saves the one
that won, so the claim is checkable rather than just reported.

```
pip install -r requirements.txt
python src/download_data.py
python src/split.py
python src/train_classifier.py --label type    # about 4 seconds on a laptop CPU
python src/predict.py "my laptop will not boot after the latest update"
```

```
ticket   my laptop will not boot after the latest update
label    Incident
took     1.39 ms on CPU

margins (not probabilities):
  Incident                 +0.078  ###############
  Change                   -0.459  ##########
  Problem                  -0.464  ##########
```

`train_classifier.py` trains the exact configuration arm 1 chose on validation,
saves it, then **reloads the saved file and grades it**, and refuses to finish if
the artifact drifts more than 0.005 from the figure published above. It currently
reproduces 0.8800 against a published 0.880 on `type`, and 0.5439 against 0.544
on `queue`. The file on disk is the thing that was measured.

Those margins are decision-function distances from a linear SVM, not calibrated
probabilities. The classifier has no honest notion of confidence and inventing
one would misrepresent it. A wide gap between first and second means the model
is unambiguous, nothing more.

`predict.py` also takes `--label queue`, a file of tickets with `--file`, piped
stdin, and `--quiet` for one bare label per line. No GPU, no API key, no network.

### The prototype demonstrates the label problem on its own

Classify three ordinary tickets against the `queue` label and the taxonomy
failure shows up without any commentary:

```
Customer Service         the vpn drops every ten minutes
Technical Support        please add a second seat to our plan
Returns and Exchanges    I want to return the keyboard I bought last week
```

A VPN outage routed to Customer Service, and a request for another seat routed to
Technical Support. The model is not confused. It is faithfully reproducing a
filing system in which those are the answers, which is the whole argument: a
method trained on your history inherits your history, including the parts of it
that are wrong.

### The saved model is not committed

It is 3.1 MB and would make the repository runnable in one command, but it is
derived from CC BY-NC 4.0 data, and shipping it inside an MIT-licensed repository
would put a non-commercial artifact under a permissive banner. Rebuilding it
takes four seconds, so the trade is not close.

## How the study was kept honest

- **One split, made once, written to disk, loaded by every arm.** Seed 42,
  stratified. A comparison across different test rows is worthless.
- **Tuned on validation, reported once on test.** Three vectorisers and two
  classifiers were compared on validation only.
- **macro-F1, not accuracy.** The classes are lopsided: Technical Support has
  8,362 rows against General Inquiry's 405. Always guessing the largest class
  scores 0.293 accuracy on `queue` but 0.045 macro-F1.
- **Costs measured, not estimated.** Token counts come from `response.usage`,
  including cache reads and writes, times published list prices.
- **Few-shot examples drawn only from the training split**, so no test ticket is
  ever shown to a model that is then graded on it.
- **A 1,000-row stratified subset of the test set** is the common ground, so the
  paid arms stay affordable and every arm is compared on identical rows.

## The label-quality check that reshaped the study

Run before any money was spent. The dataset carries two labels on the same text.

- `type` (4 classes) is learnable: word counting alone reaches 0.880 macro-F1 on
  `test_small`, 0.871 on the full 5,718-row test set.
- `queue` (10 classes) is not: the same method reaches 0.544 and 0.541, because
  the labels disagree with the text. A ticket reading *"the investment optimization tool
  encountered a crash during data analysis"* is filed under **Human Resources**.

Every class leaks into Technical Support (Human Resources sends 40.9% of its
tickets there). Merging the three technical queues does not help: macro-F1 falls
from 0.541 to 0.505 on the full test set. The text is fine. The taxonomy is not.

That is worth saying precisely, because *"the labels are wrong"* describes a
column, and the real object is a decision: somebody had the authority to define
what each department owns, and the definitions have drifted from what the work
actually is. It is not a one-time cleanup. Taxonomies drift every time a company
reorganises, so it needs an owner, not a fix.

Running the study on both labels turns it into a sharper question: **does paying
for a bigger model rescue you from bad labels?** It does not. It makes it worse.

## Tests

```
pip install pytest && python -m pytest tests/ -q
```

The suite needs no dataset, no GPU and no API key, so CI can actually run it. A
test that needs a key is a test that gets skipped, and a check nobody runs is a
comment. The handful that do need the CC BY-NC data skip themselves.

What it guards, in order of how much it would hurt to get wrong:

- **Every number in the tables above is checked against the result files.** The
  macro-F1s, the accuracies, the measured costs, and the invalid-output counts.
  This was first run by hand before publishing and caught three real defects;
  doing it by hand on every edit is not a plan.
- **Costs are recomputed** from the stored token counts times the stored prices,
  so "measured, not estimated" stays true rather than becoming a slogan.
- **The crossover formula**, including that the volume is linear in the GPU rate,
  which is the reason a figure quoted without its hourly rate is meaningless.
- **No ticket is in two splits**, and `test_small` really is drawn from `test`.
  A leak there would invalidate every score on this page.
- **The repository ships no CC BY-NC data and no trained model**, and no API key
  or local path is committed.

The suite was checked by mutation: changing one macro-F1 in this README by a
single decimal, lowering an invalid-output count, and fudging one measured cost
each failed exactly one test, and the right one.

## Honest limitations

- The tickets are **synthetic**, generated rather than collected from real
  customers. Absolute scores will not transfer to a real helpdesk. The ranking of
  methods and the shape of the cost curve should.
- One dataset, one language pair (English and German), one task family. German
  and English agree closely on every arm, so this is not one language carrying
  the result, but it is still one pair.
- Label noise in `queue` is **demonstrated by example, not quantified** against a
  human-relabelled gold set.
- `temperature` is deprecated on these models, so the API runs **cannot be made
  deterministic** and would vary slightly on a rerun.
- This is a **short-answer classification** task. Work with long generated output
  shifts the cost arithmetic, because output tokens dominate the bill.
- Arm 3, the small generative model **after** LoRA training, is not yet graded.
  The row above is that model **before** training. The trained run exists but the
  grading cell was run before training finished, so the number is outstanding.
- The fine-tuned encoder is **not reproducible to the decimal**. Two runs at the
  same seed gave 0.856 and 0.861 macro-F1 on `test_small`, because GPU kernel
  non-determinism is not controlled here. The gap to word counting survives it;
  a third decimal would not.

## Licence

The code here is MIT, see `LICENSE`.

**The dataset is not.** It is CC BY-NC 4.0, non-commercial, and is not
redistributed in this repository. Fetch it from its own source under its own
terms. Nothing here grants any right to it. Full wording in `NOTICE`, which
also covers the saved model, since a model trained on that data inherits its
licence and is therefore not committed either.

## Data

Not committed: CC BY-NC 4.0, not ours to redistribute.

```
python src/download_data.py     # fetch from Hugging Face
python src/split.py             # one fixed seeded split, used by every arm
```

Source: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets),
28,587 usable rows after cleaning, licensed CC BY-NC 4.0, DOI
[10.57967/hf/6184](https://doi.org/10.57967/hf/6184).

## Running it

```
python src/diagnose_labels.py                  # the label-quality check
python src/arm1_wordcount.py --label type      # arm 1, clean label
python src/arm1_wordcount.py --label queue     # arm 1, dirty label
bash   src/run_all_api.sh                      # arms 4 and 5, costs real money
python src/crossover.py                        # the comparison and the crossover
python src/train_classifier.py --label type    # save the winning model
python src/predict.py "ticket text here"       # classify one ticket
```

Arms 2 and 3 are in `notebooks/train_small_models.ipynb`, on a free Colab T4. Set
`LABEL_COL` at the top and run the notebook once per label.

The API arms need `ANTHROPIC_API_KEY` in the environment. Twelve runs of 1,000
tickets each cost about $8 in total.
