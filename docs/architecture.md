# Architecture

```
raw records ──► ingest ──► dedup ──► canonical postings ──┬─► TF-IDF + Naive Bayes ──► category + evidence terms
 (jsonl/csv/      │            │                            ├─► skill extraction ─────► skills + matched phrases
  generator)      │            │                            ├─► ridge + conformal ────► salary interval
                  ▼            ▼                            ├─► red flags + logistic ─► fake probability + flags
             quarantine   merge evidence                    ├─► demand series ────────► forecast + interval
             (with reasons)                                 └─► fairness slices ──────► gaps by remote/region/…
```

## Module map
| Module | Responsibility | Key idea |
|---|---|---|
| `text` | normalization, tokenization, similarity primitives | aliases for titles/companies; edit + Jaccard + cosine |
| `ingest` | validation, salary parsing, provenance | quarantine with reasons, never silent drops |
| `dedup` | entity resolution | blocking, evidence-weighted pairs, anti-chaining gate, union-find |
| `tfidf` | sparse text vectors | sublinear TF, smoothed IDF, deterministic vocabulary |
| `naive_bayes` | category routing | log-space, evidence-term explanations |
| `logistic` | binary classification | gradient descent, L2, standardized features, odds ratios |
| `skills` | taxonomy extraction | matched-phrase receipts, proficiency signals |
| `salary` | regression + intervals | ridge normal equations, split-conformal radius |
| `anomaly` | fake-posting detection | auditable red flags + classifier + outlier companion |
| `forecast` | demand time series | backtest-selected method, never eyeballed |
| `fairness` | slice evaluation | operational slices only |
| `metrics` | evaluation primitives | rank AUC, stratified splits, coverage |
| `data_gen` | fictional labeled data | labels known by construction |
| `pipeline` | orchestration | one deterministic measured run |
| `cli` | interface | eval / skills / gap / check |

## Design principles
1. **Stdlib only.** Zero runtime dependencies; the math is the documentation.
2. **Determinism.** Fixed seeds, sorted iteration, explicit tie-breaks;
   eval output is byte-identical across runs and CI enforces it.
3. **Evidence travels with judgments.** Merges, labels, flags, and
   intervals all expose why.
4. **Verified before aggregated.** Dedup and fake removal happen before
   any demand or salary statistic is computed.
5. **Honest limits in writing.** Data card, model card, and results doc
   state what the numbers cannot support.
