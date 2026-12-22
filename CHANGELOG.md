# Changelog

All notable changes to this project are documented here.
Format follows Keep a Changelog; versions follow Semantic Versioning.

## Unreleased
- Job relevance ranking (`job_relevance.py`): explainable text+skill blend, relevance-triple mining/evaluation, ranking metrics.

## [1.0.0] - 2026-12-22
### Added
- Ingestion with field validation, salary parsing, and quarantine receipts.
- Duplicate-posting entity resolution: blocking, multi-signal pair
  similarity with evidence, union-find clustering, pairwise evaluation.
- TF-IDF vectorizer (sublinear TF, smoothed IDF, uni+bigrams) from scratch.
- Multinomial Naive Bayes category classifier with per-posting evidence terms.
- Auditable skill extraction: taxonomy, alias matching, proficiency signals,
  labeled precision/recall evaluation, skill-gap analysis.
- Salary ridge regression (normal equations) with split-conformal intervals.
- Fake-posting detection: red-flag features + logistic regression from
  scratch, plus an unsupervised outlier companion.
- Labor-demand forecasting: seasonal-naive vs Holt-Winters vs autoregressive
  ridge under rolling-origin backtesting.
- Slice fairness evaluation across remote/region/seniority/source.
- Deterministic fictional labeled data generator (seed 42), measured eval
  harness, test suite, CI with determinism check, Docker image, docs,
  data card, model card, and an executed notebook with real outputs.
