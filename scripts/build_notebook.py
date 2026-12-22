#!/usr/bin/env python3
"""Build notebooks/01_exploration.ipynb with real executed outputs.

Each code cell is actually run here; its captured stdout is embedded as the
cell output, so the notebook shows genuine results, not typed-in numbers.
"""
import contextlib, io, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

CELLS = [
    ("md", "# Labor Market Intelligence — exploration\n\n"
           "Fictional labeled data (seed 42), stdlib-only models from scratch. "
           "Every output below was produced by running the cell code."),
    ("code", "import sys; sys.path.insert(0, '../src')\n"
             "from lmi.data_gen import generate_jobs, salary_by_category\n"
             "jobs = generate_jobs(n=1200, seed=42)\n"
             "print(len(jobs), 'postings;', sum(j.is_fake for j in jobs), 'fake;',\n"
             "      sum(1 for j in jobs if j.duplicate_of), 'duplicates')\n"
             "for cat, stats in salary_by_category([j for j in jobs if not j.is_fake]).items():\n"
             "    print(cat, stats)"),
    ("md", "## Deduplication: same opening, many boards"),
    ("code", "from lmi.dedup import find_duplicates, dedup_evaluation\n"
             "result = find_duplicates(jobs)\n"
             "print({k: result[k] for k in ('n_input','n_canonical','duplicate_rate','pairs_compared')})\n"
             "print(dedup_evaluation(jobs, result))\n"
             "print('example cluster:', result['clusters'][0])"),
    ("md", "## Skills with receipts"),
    ("code", "from lmi.skills import extract_skills, skill_demand, extraction_evaluation\n"
             "print(extract_skills('Expert in python with 7+ years of sql and dashboards.'))\n"
             "real = [j for j in jobs if not j.is_fake and not j.duplicate_of]\n"
             "print({k: extraction_evaluation(real)[k] for k in ('precision','recall','f1')})\n"
             "print(skill_demand(real)[:5])"),
    ("md", "## Salary with a conformal interval, not a guess"),
    ("code", "import random\n"
             "from lmi.salary import ConformalSalaryModel\n"
             "pool = [j for j in real if j.salary_mid]\n"
             "random.Random(42).shuffle(pool)\n"
             "n = len(pool)\n"
             "model = ConformalSalaryModel(alpha=0.10).fit(pool[:int(n*.6)], pool[int(n*.6):int(n*.8)])\n"
             "print(model.evaluate(pool[int(n*.8):]))\n"
             "print(model.predict_interval(pool[-1]))\n"
             "print(model.model.coefficients()[:5])"),
    ("md", "## Fake postings: probability plus named flags"),
    ("code", "from lmi.anomaly import FakeJobDetector\n"
             "from lmi.metrics import stratified_split\n"
             "train, test = stratified_split(jobs, lambda j: j.is_fake, test_frac=0.3, seed=42)\n"
             "detector = FakeJobDetector().fit(train)\n"
             "ev = detector.evaluate(test)\n"
             "print({k: ev[k] for k in ('accuracy','fake_f1','roc_auc','log_loss','n','n_fake_labeled')})\n"
             "fake = next(j for j in test if j.is_fake)\n"
             "print(detector.predict_one(fake))"),
    ("md", "## Verified demand forecast (dupes and fakes excluded)"),
    ("code", "from lmi.data_gen import demand_series\n"
             "from lmi.forecast import forecast_demand\n"
             "fc = forecast_demand(demand_series(jobs), horizon=28)\n"
             "print('method:', fc['method'])\n"
             "print('backtest:', fc['backtest']['methods'])\n"
             "print('next 7 days:', fc['point_forecast'][:7])\n"
             "print('recent 7d mean:', fc['recent_7d_mean'], 'prior:', fc['prior_7d_mean'])"),
    ("md", "## Honest limits\n\nTemplate text is separable, so several metrics "
           "saturate. Dedup precision and conformal coverage are the numbers "
           "to watch. See `docs/results.md`."),
]

def main():
    namespace: dict = {}
    cells = []
    for kind, source in CELLS:
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": source.splitlines(keepends=True)})
            continue
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, "<notebook-cell>", "exec"), namespace)
        cells.append({
            "cell_type": "code", "execution_count": len(cells) + 1,
            "metadata": {}, "source": source.splitlines(keepends=True),
            "outputs": [{"output_type": "stream", "name": "stdout",
                         "text": buffer.getvalue().splitlines(keepends=True)}],
        })
    notebook = {"cells": cells,
                "metadata": {"kernelspec": {"display_name": "Python 3",
                                            "language": "python", "name": "python3"},
                             "language_info": {"name": "python", "version": "3.12"}},
                "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(os.path.dirname(__file__), "..", "notebooks",
                       "01_exploration.ipynb")
    with open(out, "w") as fh:
        json.dump(notebook, fh, indent=1)
        fh.write("\n")
    print("wrote", out)

if __name__ == "__main__":
    main()
