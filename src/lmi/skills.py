"""Skill extraction: curated taxonomy + phrase matching + context signals.

A resume-to-record system lives or dies on whether the skills it claims are
actually in the text. Extraction here is deliberately auditable: every skill
returned carries the exact phrase that triggered it and a proficiency signal
read from nearby language ('expert in', 'familiar with', '5+ years').
"""
from __future__ import annotations
import re
from functools import lru_cache
from collections import Counter
from .text import normalize_text

TAXONOMY: dict[str, dict] = {
    "python": {"aliases": ["python"], "family": "programming"},
    "sql": {"aliases": ["sql", "structured query language"], "family": "data"},
    "machine learning": {"aliases": ["machine learning", "ml models", "ml"], "family": "ai"},
    "statistics": {"aliases": ["statistics", "statistical analysis", "a/b testing", "ab testing"], "family": "data"},
    "data visualization": {"aliases": ["data visualization", "dashboards", "dashboarding", "tableau", "power bi"], "family": "data"},
    "etl": {"aliases": ["etl", "data pipelines", "data pipeline"], "family": "data"},
    "nlp": {"aliases": ["nlp", "natural language processing", "text mining"], "family": "ai"},
    "deep learning": {"aliases": ["deep learning", "neural networks", "pytorch", "tensorflow"], "family": "ai"},
    "excel": {"aliases": ["excel", "spreadsheets"], "family": "tools"},
    "project management": {"aliases": ["project management", "program management", "roadmapping"], "family": "leadership"},
    "operations management": {"aliases": ["operations management", "store operations", "multi-unit"], "family": "operations"},
    "inventory management": {"aliases": ["inventory management", "inventory control", "shrink reduction", "shrink"], "family": "operations"},
    "p&l management": {"aliases": ["p&l", "profit and loss", "budget management"], "family": "operations"},
    "team leadership": {"aliases": ["team leadership", "hiring and training", "coaching teams", "people management"], "family": "leadership"},
    "customer experience": {"aliases": ["customer experience", "customer service", "client relations"], "family": "operations"},
    "sales": {"aliases": ["sales growth", "revenue growth", "merchandising"], "family": "operations"},
    "javascript": {"aliases": ["javascript", "typescript", "react", "node.js"], "family": "programming"},
    "cloud": {"aliases": ["aws", "azure", "gcp", "cloud infrastructure"], "family": "engineering"},
    "apis": {"aliases": ["rest apis", "api design", "apis"], "family": "engineering"},
    "experimentation": {"aliases": ["experimentation", "experiment design", "causal inference"], "family": "data"},
    "forecasting": {"aliases": ["forecasting", "demand planning", "time series"], "family": "data"},
    "communication": {"aliases": ["stakeholder communication", "executive communication", "presentation skills"], "family": "leadership"},
    "recruiting": {"aliases": ["recruiting", "talent acquisition", "candidate screening"], "family": "people"},
    "compliance": {"aliases": ["compliance", "audit readiness", "loss prevention"], "family": "operations"},
}

_EXPERT = re.compile(r"(expert|advanced|deep expertise|principal|lead)\b[^.]{0,40}$")
_BASIC = re.compile(r"(familiar|exposure|basic|introductory|learning)\b[^.]{0,40}$")
_YEARS = re.compile(r"(\d+)\+?\s*years?[^.]{0,40}$")

_PATTERNS = {alias: re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")
             for meta in TAXONOMY.values() for alias in meta["aliases"]}

def _proficiency(text_before: str) -> str:
    window = text_before[-80:]
    years = _YEARS.search(window)
    if years and int(years.group(1)) >= 5:
        return "expert"
    if _EXPERT.search(window):
        return "expert"
    if years and int(years.group(1)) >= 2:
        return "proficient"
    if _BASIC.search(window):
        return "familiar"
    return "proficient"

@lru_cache(maxsize=8192)
def _extract_cached(text: str) -> tuple:
    return tuple(tuple(sorted(item.items())) for item in _extract_uncached(text))

def extract_skills(text: str) -> list[dict]:
    return [dict(item) for item in _extract_cached(text)]

def _extract_uncached(text: str) -> list[dict]:
    lowered = " " + normalize_text(text).replace("&", "&") + " "
    # normalize_text turns & into 'and'; keep a p&l-friendly copy too
    raw = " " + text.lower() + " "
    found: dict[str, dict] = {}
    for skill, meta in TAXONOMY.items():
        for alias in meta["aliases"]:
            for haystack in (lowered, raw):
                if alias not in haystack:
                    continue
                pattern = _PATTERNS[alias]
                match = pattern.search(haystack)
                if match:
                    if skill not in found:
                        found[skill] = {
                            "skill": skill, "family": meta["family"],
                            "matched_phrase": alias,
                            "proficiency": _proficiency(haystack[:match.start()]),
                            "mentions": len(pattern.findall(haystack)),
                        }
                    break
            if skill in found:
                break
    return sorted(found.values(), key=lambda s: s["skill"])

def skill_names(text: str) -> list[str]:
    return [s["skill"] for s in extract_skills(text)]

def skill_demand(jobs) -> list[dict]:
    counter: Counter = Counter()
    families: Counter = Counter()
    for job in jobs:
        for item in extract_skills(job.text_blob()):
            counter[item["skill"]] += 1
            families[item["family"]] += 1
    total = max(len(jobs), 1)
    return [{"skill": s, "postings": c, "share": round(c/total, 4),
             "family": TAXONOMY[s]["family"]}
            for s, c in sorted(counter.items(), key=lambda x: (-x[1], x[0]))]

def extraction_evaluation(jobs) -> dict:
    """Precision/recall against labeled skills on fictional postings."""
    tp = fp = fn = 0
    per_skill: dict[str, dict] = {}
    for job in jobs:
        predicted = set(skill_names(job.text_blob()))
        truth = set(job.skills_labeled)
        tp += len(predicted & truth); fp += len(predicted - truth); fn += len(truth - predicted)
        for skill in predicted | truth:
            row = per_skill.setdefault(skill, {"tp":0,"fp":0,"fn":0})
            if skill in predicted and skill in truth: row["tp"] += 1
            elif skill in predicted: row["fp"] += 1
            else: row["fn"] += 1
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return {"precision": round(prec,4), "recall": round(rec,4), "f1": round(f1,4),
            "tp": tp, "fp": fp, "fn": fn,
            "per_skill": {k: per_skill[k] for k in sorted(per_skill)}}

def skill_gap(candidate_skills, job_skills) -> dict:
    have, need = set(candidate_skills), set(job_skills)
    matched = sorted(have & need); missing = sorted(need - have)
    return {"matched": matched, "missing": missing,
            "coverage": round(len(matched)/len(need),4) if need else 1.0}
