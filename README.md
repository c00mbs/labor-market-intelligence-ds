# Labor Market Intelligence — Data Science + NLP + ML

**Applied to a job and heard nothing? Was the posting even real, was it the
same opening re-posted five times, and is the salary band honest?**

This project builds the intelligence layer a verified-jobs / career-proof
product needs, end to end, in **pure standard-library Python** — every model
implemented from scratch, every number measured on held-out labeled data,
every judgment shipped with its evidence.

> **Data notice:** all data is **fictional and template-generated** with
> labels known by construction (`src/lmi/data_gen.py`, seed 42). No real
> postings, companies, people, or salaries. Metrics below measure the
> pipeline against that labeled ground truth; they are **not** real-world
> accuracy claims. See [docs/data_card.md](docs/data_card.md) and the honest
> limits in [docs/results.md](docs/results.md).

## What it does

| Stage | Method (from scratch) | Measured result (seed 42, n=1,200) |
|---|---|---|
| Ingestion + quarantine | field validation, salary parsing (`$95k`, `$55/hr`→annual), provenance report | 1,200 accepted, 0 quarantined |
| Duplicate entity resolution | blocking → multi-signal pair similarity with evidence → union-find, anti-chaining body-text gate | pairwise **P 0.65 / R 1.00 / F1 0.79**; 1,200 → 1,009 canonical |
| Category routing (NLP) | TF-IDF (uni+bigrams, sublinear TF, smoothed IDF) + Multinomial Naive Bayes, evidence terms per posting | accuracy **1.00**, macro-F1 **1.00** (240 held out — templates are separable; see limits) |
| Skill extraction | 24-skill taxonomy, alias matching, proficiency signals, matched-phrase receipts | **P 0.95 / R 1.00 / F1 0.97** vs labeled skills |
| Salary + uncertainty | ridge regression (normal equations) + **split-conformal** 90% intervals | R² **0.92**, MAE **$6,757**, coverage **0.891** vs 0.90 target, mean width $25,190 |
| Fake-posting detection | red-flag features + logistic regression (gradient descent), named flags per verdict; unsupervised outlier companion | ROC-AUC **1.00**, F1 **1.00** (303 held out, 15 fake) |
| Demand forecasting | seasonal-naive vs Holt-Winters vs autoregressive ridge, rolling-origin backtest | AR wins: backtest MAE **2.55** postings/day; 28-day forecast with interval |
| Fairness slices | accuracy/MAE by remote, region, seniority, source — no protected attributes inferred | category gap **0.00** across regions; salary MAE reported per slice |

Full numbers: [eval/results.json](eval/results.json) ·
[docs/results.md](docs/results.md) · [docs/methodology.md](docs/methodology.md)

## Why these choices

- **Receipts over verdicts.** A duplicate merge lists its similarity
  evidence; a category prediction lists the terms that drove it; a fake-job
  flag names the red flags that fired; a salary estimate ships with a
  calibrated interval. A career-proof product cannot ask for trust it does
  not show its work for.
- **Verified demand only.** Forecasts count canonical, non-fake postings —
  duplicates and scams are removed *before* anyone reads a trend line.
- **Uncertainty is a feature.** Split-conformal intervals carry a
  finite-sample coverage guarantee under exchangeability, and the empirical
  coverage is measured, not assumed.
- **From scratch, on purpose.** TF-IDF, Naive Bayes, logistic regression,
  ridge via Gaussian elimination, Holt-Winters, conformal calibration,
  entity resolution — no scikit-learn, no numpy. The math is in the code,
  readable and testable. Runtime dependencies: **zero**.

## Quickstart

```bash
# no install needed for the library (stdlib only)
PYTHONPATH=src python3 scripts/run_eval.py          # full measured evaluation
PYTHONPATH=src python3 -m lmi.cli skills "Expert in python, 7+ years of sql and dashboards"
PYTHONPATH=src python3 -m lmi.cli gap --have "python,sql" \
    --job "We need python, machine learning and stakeholder communication"
PYTHONPATH=src python3 -m lmi.cli check --index 3   # fake-posting check with flags

pip install -r requirements.lock                    # dev/test only (pytest)
PYTHONPATH=src python3 -m pytest -q                 # test suite
docker build -t labor-market-intelligence-ds . && docker run labor-market-intelligence-ds
```

Eval output is deterministic: same seed → byte-identical
`eval/results.json` (CI verifies this on every run).

## Repository layout

```
src/lmi/          text · ingest · dedup · tfidf · naive_bayes · logistic
                  skills · salary (conformal) · anomaly · forecast
                  fairness · metrics · data_gen · pipeline · cli
tests/            unit + domain + end-to-end tests importing the real modules
scripts/          run_eval.py — measured evaluation harness
eval/             results.json (generated, deterministic)
notebooks/        executed exploration notebook with real outputs
docs/             methodology · results · architecture · data card · model card
data/             sample_jobs.jsonl (25 fictional labeled postings)
config/           default.json — every hyperparameter in one place
```

## Job relevance ranking + triples

`job_relevance.py` ranks postings for a candidate skill profile as a
stated blend -- TF-IDF text cosine + labelled-skill coverage -- returning
both components and matched/missing skills per posting, so every rank is
explainable. Grading uses relevance triples mined from the fictional
labels (relevant = shares the profile's skills; distractor = different
category, no shared labelled skill). Measured (300 fictional postings,
100 triples): triple accuracy 0.970, mean margin 0.368. Ranking
mechanics on fictional data only; a relevance score is never a claim
about a person.

## Honest limits (read before quoting any number)

Template-generated text is far more separable than real postings, which is
why category and fake-detection metrics saturate. The duplicate detector's
precision (0.65) is the most realistic number here: same-employer
boilerplate cousins still chain-merge. Salary intervals assume
exchangeability between calibration and future postings. Nothing here has
seen a real job board. The value is the verified pipeline discipline —
ingest, dedupe, classify, extract, estimate with intervals, detect fakes,
forecast, slice-check — ready to be re-measured on real labeled data.

## Author

Stephanie Coombs — retail operations leader turned data scientist; founder
of Beecome, building proof-of-work career infrastructure. This project is
the analytical companion to that mission: *people are what they do, and the
market should be able to prove what it posted.*

Proprietary — versions released on or before December 23, 2026 were MIT-licensed (copies lawfully obtained remain under MIT); all later versions, builds, and add-ons are proprietary. See [LICENSE](LICENSE), [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md).
