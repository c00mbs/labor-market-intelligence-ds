# Contributing

Thanks for helping make job-market data more honest.

## Ground rules
1. **Stdlib only at runtime.** New models are implemented from scratch with
   the math explained in docstrings — that is the point of this repo.
2. **Fictional data only.** Never commit real postings, real companies'
   non-public data, or personal information. Extend the generator in
   `src/lmi/data_gen.py` instead, with labels known by construction.
3. **Measured, not claimed.** Any model change must come with held-out
   metrics from `scripts/run_eval.py` and a note in `docs/results.md`.
4. **Receipts over verdicts.** Outputs that judge a posting must expose the
   evidence (flags, terms, intervals) behind the judgment.
5. **No protected-attribute inference.** Fairness work uses operational
   slices (remote/region/seniority/source) only.

## Workflow
```bash
pip install -r requirements.lock   # dev/test only
PYTHONPATH=src python -m pytest -q
PYTHONPATH=src python scripts/run_eval.py
```
Eval output must be byte-identical across repeated runs with the same seed;
CI checks this. If your change intentionally moves metrics, update
`eval/results.json`, `docs/results.md`, and `CHANGELOG.md` together.

## Style
- Type hints and docstrings on public functions.
- Deterministic ordering everywhere (sorted keys, explicit tie-breaks).
- Tests import the real modules; no mocking of the code under test.
