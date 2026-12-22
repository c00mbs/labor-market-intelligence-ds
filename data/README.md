# Data

`sample_jobs.jsonl` — 25 fictional labeled postings drawn from the
deterministic generator (`src/lmi/data_gen.py`, seed 42). The full
1,200-posting evaluation set is regenerated on demand; it is not committed
as a bulk file because the generator *is* the dataset, with labels known
by construction. See `docs/data_card.md`. No real postings, companies,
people, or salaries appear anywhere in this repository.
