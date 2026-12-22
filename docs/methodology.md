# Methodology

## Problem framing
Job seekers cannot tell whether a posting is real, unique, fairly priced,
or still open; employers cannot prove their postings were seen. This
project treats the posting itself as the unit of verification and builds
seven measured stages around it. All data is fictional and labeled by
construction so every stage can be evaluated against ground truth.

## 1. Ingestion (`lmi.ingest`)
Records are validated field by field (title, company, description length,
salary plausibility). Salary strings are parsed across formats
(`$95,000-$125,000`, `95k-125k`, `$55/hr` annualized at 2,080 hours, bare
thousands). Invalid or duplicate-ID records are **quarantined with a
reason**, never silently dropped. A provenance report summarizes sources,
categories, salary coverage, and remote share.

## 2. Duplicate entity resolution (`lmi.dedup`)
- **Blocking:** candidates share a normalized company first token or a
  location+title-token key, avoiding all-pairs comparison
  (33,110 pairs compared out of ~719k possible at n=1,200).
- **Pair similarity:** weighted blend of title Jaccard, title edit
  similarity, company token/char-ngram similarity, description cosine,
  location match, and salary ratio. A hard company gate prevents
  boilerplate cousins at different employers from merging.
- **Anti-chaining gate:** merges additionally require description cosine
  ≥ 0.90, because a repost keeps near-identical body text.
- **Clustering:** union-find; the canonical posting is the most complete
  member (longest description, salary present, earliest).
- **Evaluation:** pairwise precision/recall/F1 against labeled
  `duplicate_of` ground truth.

## 3. Category classification (`lmi.tfidf`, `lmi.naive_bayes`)
TF-IDF with unigrams+bigrams, sublinear term frequency
(`1 + log tf`), smoothed IDF (`log((1+N)/(1+df)) + 1`), L2 normalization,
min_df=2, max_df=90%, vocabulary capped at 3,000 (2,602 realized).
Multinomial Naive Bayes (α=0.5) in log space over five categories
(data_science, operations, engineering, people, product), stratified
75/25 split. Each prediction can be explained by the terms with the
largest log-probability delta versus the runner-up class.

## 4. Skill extraction (`lmi.skills`)
A 24-skill taxonomy with aliases and families. Matching is word-boundary
regex over normalized text; each hit returns the matched phrase, mention
count, and a proficiency signal read from nearby language
("expert in", "7+ years", "familiar with"). Evaluated as set
precision/recall against labeled skills. Skill demand is aggregated over
canonical real postings only.

## 5. Salary regression + conformal intervals (`lmi.salary`)
Features: seniority level, remote, high-cost location, skill count and
family counts, description length, title length, category one-hots.
Ridge regression (λ=10) on standardized features via normal equations and
Gaussian elimination with partial pivoting. Data is split
train/calibrate/test (60/20/20); the conformal radius is the
finite-sample-corrected 90% quantile of calibration absolute residuals.
Reported: MAE, RMSE, R², MAPE, empirical coverage vs the 90% target, and
mean interval width.

## 6. Fake-posting detection (`lmi.anomaly`, `lmi.logistic`)
Fourteen auditable red-flag features: free-mail contact, scam-phrase
count, urgency language, vague duties, caps/exclamation ratios, salary
implausibility for seniority, company never named in the body,
off-platform apply link, thin description, token diversity. Logistic
regression (full-batch gradient descent, L2, standardized features,
decaying step) is trained on a stratified split; verdicts ship with the
named flags that fired. An unsupervised z-distance outlier ranking is
reported as a label-free companion.

## 7. Demand forecasting (`lmi.forecast`)
Daily counts of **verified** postings (canonical, non-fake) over 180 days
with trend + weekly seasonality in the generator. Three methods compete
under rolling-origin backtesting (4 origins, 14-day horizon):
seasonal-naive, Holt-Winters (additive trend/seasonality), and an
autoregressive ridge on lags (1,2,3,7,14). The winner forecasts 28 days
with an approximate 80% interval derived from backtest MAE, labeled as
approximate. Per-category 14-day forecasts are reported alongside.

## 8. Fairness slices (`lmi.fairness`)
Accuracy and salary MAE/signed error are sliced by remote vs on-site,
region, seniority, and source, with max-min gaps and minimum slice sizes.
No protected attributes are inferred or used; slices are operational,
chosen because a model that collapses on one slice quietly buries real
candidates from that slice.

## Reproducibility
Fixed seed (42), deterministic ordering and tie-breaks everywhere,
sorted JSON keys. `scripts/run_eval.py` regenerates `eval/results.json`
byte-identically; CI runs the eval twice and diffs.
