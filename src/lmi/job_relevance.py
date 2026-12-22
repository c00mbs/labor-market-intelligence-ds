"""Job relevance ranking + relevance-triple evaluation.

The pipeline classifies, deduplicates, and prices postings; this companion
answers the candidate-side question -- *which postings are relevant to
this skill profile, in what order, and can that ranking be graded?*

``JobRelevanceRanker`` scores a posting for a candidate profile as a
stated blend, never a black box:

    score = w_text * TF-IDF cosine(profile text, posting text)
          + w_skill * skill coverage (matched / required labelled skills)

Both components are returned per posting, so every rank is explainable
("ranked #2: text 0.41, covers 3/4 skills, missing: sql").

Grading uses relevance triples -- (profile, relevant job, distractor
job) -- mined from the fictional labelled data: a relevant job shares
labelled skills with the profile; a distractor shares none and sits in a
different category. Triple accuracy, margins, failures, and ranking
metrics (Recall@k / MRR / nDCG@k) are reported with the fictional-data
label attached. This grades ranking mechanics, not real hiring outcomes,
and a relevance score is never a claim about a person.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .ingest import JobPosting
from .skills import extract_skills, skill_gap
from .tfidf import TfidfVectorizer, sparse_cosine


@dataclass(frozen=True)
class RelevanceTriple:
    profile_skills: tuple
    relevant_id: str
    distractor_id: str

    def __post_init__(self):
        if not self.profile_skills:
            raise ValueError("profile_skills must be non-empty")
        if self.relevant_id == self.distractor_id:
            raise ValueError("relevant_id and distractor_id must differ")


class JobRelevanceRanker:
    """Explainable profile->posting relevance over a fixed posting set."""

    def __init__(self, jobs: list[JobPosting], w_text: float = 0.6,
                 w_skill: float = 0.4):
        if not jobs:
            raise ValueError("jobs must be non-empty")
        if w_text < 0 or w_skill < 0 or w_text + w_skill == 0:
            raise ValueError("weights must be non-negative and not both zero")
        total = w_text + w_skill
        self.w_text, self.w_skill = w_text / total, w_skill / total
        self.jobs = list(jobs)
        self._by_id = {job.job_id: job for job in self.jobs}
        self._index_of = {job.job_id: i for i, job in enumerate(self.jobs)}
        self._profile_cache: dict = {}
        if len(self._by_id) != len(self.jobs):
            raise ValueError("duplicate job_id")
        self.vectorizer = TfidfVectorizer(min_df=1)
        self._vectors = self.vectorizer.fit_transform(
            [job.text_blob() for job in self.jobs])
        self._job_skills = {
            job.job_id: sorted({s["skill"]
                                for s in extract_skills(job.text_blob())}
                               | set(job.skills_labeled))
            for job in self.jobs}

    def score(self, profile_skills, job_id: str) -> dict:
        """Blended score + both components + matched/missing skills."""
        if job_id not in self._by_id:
            raise KeyError(f"unknown job_id {job_id!r}")
        cache_key = tuple(profile_skills)
        if cache_key not in self._profile_cache:
            self._profile_cache[cache_key] = self.vectorizer.transform_one(
                " ".join(profile_skills))
        profile_vec = self._profile_cache[cache_key]
        idx = self._index_of[job_id]
        text_score = sparse_cosine(profile_vec, self._vectors[idx])
        gap = skill_gap(list(profile_skills), self._job_skills[job_id])
        blended = self.w_text * text_score + self.w_skill * gap["coverage"]
        return {"job_id": job_id, "score": round(blended, 6),
                "text_score": round(text_score, 6),
                "skill_coverage": gap["coverage"],
                "matched_skills": gap["matched"],
                "missing_skills": gap["missing"]}

    def rank(self, profile_skills, top_k: int = 10) -> list[dict]:
        """Top-k postings for a profile, deterministic tie-break by id."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scored = [self.score(profile_skills, job.job_id) for job in self.jobs]
        scored.sort(key=lambda r: (-r["score"], r["job_id"]))
        return scored[:top_k]


def ranking_metrics(ranked_ids, relevant_ids, ks=(1, 5, 10)):
    """Recall@k, MRR, nDCG@k for one ranked list (binary gains)."""
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("relevant_ids must be non-empty")
    ranked = list(ranked_ids)
    out = {}
    for k in ks:
        if k <= 0:
            raise ValueError("k must be positive")
        hits = sum(1 for rid in ranked[:k] if rid in relevant)
        out[f"recall@{k}"] = hits / len(relevant)
        dcg = sum(1.0 / math.log2(i + 2)
                  for i, rid in enumerate(ranked[:k]) if rid in relevant)
        ideal = sum(1.0 / math.log2(i + 2)
                    for i in range(min(k, len(relevant))))
        out[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
    out["mrr"] = next((1.0 / (i + 1) for i, rid in enumerate(ranked)
                       if rid in relevant), 0.0)
    return out


def make_triples(jobs: list[JobPosting], max_triples: int = 500,
                 seed: int = 42) -> list[RelevanceTriple]:
    """Mine triples from labelled skills/categories (fictional data).

    For each job with labelled skills, the profile is that job's skill
    set, the relevant posting is the job itself, and the distractor is
    the first (seed-rotated) job from another category sharing no
    labelled skill. Deterministic for a given seed and job order.
    """
    import random
    if max_triples <= 0:
        raise ValueError("max_triples must be positive")
    rng = random.Random(seed)
    labelled = [j for j in jobs if j.skills_labeled]
    order = list(range(len(labelled)))
    rng.shuffle(order)
    triples = []
    for pos in order:
        job = labelled[pos]
        skills = set(job.skills_labeled)
        distractors = [other for other in jobs
                       if other.job_id != job.job_id
                       and other.category != job.category
                       and not (set(other.skills_labeled) & skills)]
        if not distractors:
            continue
        distractor = distractors[rng.randrange(len(distractors))]
        triples.append(RelevanceTriple(tuple(sorted(skills)), job.job_id,
                                       distractor.job_id))
        if len(triples) >= max_triples:
            break
    return triples


def evaluate_triples(ranker: JobRelevanceRanker, triples) -> dict:
    """Win/tie/loss + margins + failures for relevance triples."""
    triples = list(triples)
    if not triples:
        raise ValueError("triples must be non-empty")
    wins = ties = losses = 0
    margins, failures = [], []
    for triple in triples:
        rel = ranker.score(triple.profile_skills, triple.relevant_id)["score"]
        dis = ranker.score(triple.profile_skills,
                           triple.distractor_id)["score"]
        margins.append(rel - dis)
        if rel > dis:
            wins += 1
        else:
            kind = "tie" if rel == dis else "loss"
            ties += kind == "tie"
            losses += kind == "loss"
            failures.append({
                "profile_skills": list(triple.profile_skills),
                "relevant_id": triple.relevant_id,
                "distractor_id": triple.distractor_id, "kind": kind,
                "relevant_score": rel, "distractor_score": dis})
    n = len(triples)
    return {"n_triples": n, "wins": wins, "ties": ties, "losses": losses,
            "triple_accuracy": round((wins + 0.5 * ties) / n, 6),
            "mean_margin": round(sum(margins) / n, 6),
            "min_margin": round(min(margins), 6),
            "failures": failures[:20],
            "label": "fictional labelled postings — ranking mechanics only"}
