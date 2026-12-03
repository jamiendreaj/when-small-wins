# when-small-wins

**The question:** everyone publishes "my small fine-tuned model matched the big
expensive one, for a fraction of the cost." Nobody publishes where that stops
being true.

This measures it. One task, one fixed set of tickets, five ways of doing the job,
all judged on identical test data:

| # | method | where it runs | cost to run |
|---|--------|---------------|-------------|
| 1 | word counting, no AI (TF-IDF + linear model) | laptop CPU | nothing |
| 2 | a small text sorter we train (XLM-RoBERTa base) | free Colab GPU | GPU time |
| 3 | a small generative model we train (Qwen2.5-1.5B + LoRA) | free Colab GPU | GPU time |
| 4 | a frontier model, asked plainly | API | per call |
| 5 | a frontier model, asked properly with examples | API | per call |

Reported for each: how right it was, how fast, and what it costs per thousand
tickets. Then the number nobody publishes: **the volume at which each option
becomes the cheapest way to hit a given accuracy bar.**

## The thing we found before we spent any money

The dataset has two labels on the same ticket text. One is clean, one is not.

- `type` (4 answers) is **learnable**: word counting alone scores 0.871 macro-F1.
- `queue` (10 answers) is **not**: the same method scores 0.541, because the
  labels are wrong. A ticket reading *"the investment optimization tool
  encountered a crash during data analysis"* is filed under **Human Resources**.

So the study runs on both, which turns it into a sharper question:

> Does paying for a bigger model rescue you from bad labels?

## Honest limitations

- The tickets are **synthetic**, generated rather than collected from real
  customers. Absolute scores will not transfer to a real helpdesk. The
  *ranking* of methods and the *shape* of the cost curve should.
- One dataset, one language pair (English and German), one task family.
- `queue` label noise is demonstrated by example, not quantified against a
  human-relabelled gold set.

## Data

Not committed: CC BY-NC 4.0, not ours to redistribute.

```
python src/download_data.py     # fetch from Hugging Face
python src/split.py             # one fixed seeded split, used by every arm
```

Source: [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
(28,587 rows, DOI 10.57967/hf/6184). The same file used in
[arXiv:2603.27355](https://arxiv.org/pdf/2603.27355).

## Running it

```
python src/arm1_wordcount.py --label type      # arm 1, clean label
python src/arm1_wordcount.py --label queue     # arm 1, dirty label
python src/diagnose_labels.py                  # the label-quality check
```

Arms 2 and 3: `notebooks/train_small_models.ipynb` on a free Colab T4.
Set `LABEL_COL` and run once per label.
