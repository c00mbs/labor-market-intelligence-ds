"""Command-line interface: python -m lmi.cli <command>"""
from __future__ import annotations
import argparse, json, sys
from .anomaly import FakeJobDetector
from .data_gen import generate_jobs
from .pipeline import run_pipeline
from .skills import extract_skills, skill_gap

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lmi",
        description="Labor Market Intelligence (fictional labeled data demo)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_eval = sub.add_parser("eval", help="run full measured evaluation")
    p_eval.add_argument("--n", type=int, default=1200)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--out", default="")
    p_skills = sub.add_parser("skills", help="extract skills from text")
    p_skills.add_argument("text")
    p_gap = sub.add_parser("gap", help="candidate skills vs job text")
    p_gap.add_argument("--have", required=True, help="comma-separated skills")
    p_gap.add_argument("--job", required=True, help="job description text")
    p_fake = sub.add_parser("check", help="fake-posting check on generated sample")
    p_fake.add_argument("--index", type=int, default=0)
    args = parser.parse_args(argv)

    if args.command == "eval":
        results = run_pipeline(n_jobs=args.n, seed=args.seed)
        text = json.dumps(results, indent=2, sort_keys=True)
        if args.out:
            with open(args.out, "w") as fh:
                fh.write(text + "\n")
            print(f"wrote {args.out}")
        print(text)
        return 0
    if args.command == "skills":
        print(json.dumps(extract_skills(args.text), indent=2))
        return 0
    if args.command == "gap":
        have = [s.strip() for s in args.have.split(",") if s.strip()]
        need = [s["skill"] for s in extract_skills(args.job)]
        print(json.dumps(skill_gap(have, need), indent=2))
        return 0
    if args.command == "check":
        jobs = generate_jobs(n=600, seed=42)
        detector = FakeJobDetector().fit(jobs)
        job = jobs[args.index % len(jobs)]
        print(json.dumps({"title": job.title, "company": job.company,
                          **detector.predict_one(job)}, indent=2))
        return 0
    return 2

if __name__ == "__main__":
    sys.exit(main())
