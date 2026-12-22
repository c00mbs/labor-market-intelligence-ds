#!/usr/bin/env python3
"""Run the full measured evaluation and write eval/results.json."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmi.pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()
    results = run_pipeline(n_jobs=args.n, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"wrote {args.out}")
    print("category accuracy", results["category_classification"]["accuracy"])
    print("skill F1", results["skill_extraction"]["f1"])
    print("fake ROC-AUC", results["fake_detection"]["roc_auc"])
    print("salary coverage", results["salary_conformal"]["empirical_coverage"],
          "target", results["salary_conformal"]["conformal_target_coverage"])
    print("dedup pairwise F1", results["deduplication_evaluation"]["pairwise_f1"])
    print("forecast method", results["demand_forecast"]["method"])

if __name__ == "__main__":
    main()
