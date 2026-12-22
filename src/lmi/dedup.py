"""Entity resolution for duplicate job postings.

The same opening re-posted across boards with a tweaked title, a company
suffix, or a paraphrased first paragraph is the oldest trick in job-board
inflation. This module blocks candidates cheaply, compares them on several
independent signals, and clusters with union-find. Every merge carries its
evidence so a human can audit why two postings became one.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from .ingest import JobPosting
from .text import (char_ngrams, cosine_counts, edit_similarity, jaccard,
                   normalize_text, tokenize)

class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root
    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic: lexicographically smaller id becomes root
            lo, hi = sorted([ra, rb])
            self.parent[hi] = lo

def pair_similarity(a: JobPosting, b: JobPosting) -> dict:
    title_j = jaccard(set(a.norm_title.split()), set(b.norm_title.split()))
    title_e = edit_similarity(a.norm_title, b.norm_title)
    company_j = jaccard(set(a.norm_company.split()), set(b.norm_company.split()))
    company_c = jaccard(char_ngrams(a.norm_company), char_ngrams(b.norm_company))
    desc_c = cosine_counts(Counter(tokenize(a.description)),
                           Counter(tokenize(b.description)))
    loc_match = 1.0 if normalize_text(a.location) == normalize_text(b.location) else 0.0
    salary_match = 0.5
    if a.salary_mid and b.salary_mid:
        ratio = min(a.salary_mid, b.salary_mid)/max(a.salary_mid, b.salary_mid)
        salary_match = ratio
    combined = (0.30*title_j + 0.10*title_e + 0.20*max(company_j, company_c)
                + 0.30*desc_c + 0.05*loc_match + 0.05*salary_match)
    return {"title_jaccard": round(title_j,4), "title_edit": round(title_e,4),
            "company": round(max(company_j, company_c),4),
            "description_cosine": round(desc_c,4), "location_match": loc_match,
            "salary_ratio": round(salary_match,4), "combined": round(combined,4)}

def _blocking_keys(job: JobPosting) -> list[str]:
    keys = []
    company_tokens = job.norm_company.split()
    if company_tokens:
        keys.append("co:" + company_tokens[0])
    title_tokens = [t for t in job.norm_title.split() if len(t) > 3]
    if title_tokens:
        # location-scoped title block: catches employer-name variants
        # without comparing every "manager" posting on the board
        keys.append("lt:" + normalize_text(job.location) + ":" + title_tokens[0])
    return keys

class _Prepared:
    """Precomputed comparison features; pair checks stay O(small)."""
    __slots__ = ("job","title_set","company_set","company_grams","desc_counter","loc")
    def __init__(self, job):
        self.job = job
        self.title_set = set(job.norm_title.split())
        self.company_set = set(job.norm_company.split())
        self.company_grams = char_ngrams(job.norm_company)
        self.desc_counter = Counter(tokenize(job.description))
        self.loc = normalize_text(job.location)

def _fast_similarity(a: _Prepared, b: _Prepared) -> dict:
    ja, jb = a.job, b.job
    company = max(jaccard(a.company_set, b.company_set),
                  jaccard(a.company_grams, b.company_grams))
    if company < 0.5:
        return {"company": round(company,4), "combined": 0.0}
    title_j = jaccard(a.title_set, b.title_set)
    if title_j < 0.34:
        return {"company": round(company,4), "title_jaccard": round(title_j,4),
                "combined": round(0.30*title_j + 0.20*company,4)}
    desc_c = cosine_counts(a.desc_counter, b.desc_counter)
    title_e = edit_similarity(ja.norm_title, jb.norm_title)
    loc_match = 1.0 if a.loc == b.loc else 0.0
    salary_match = 0.5
    if ja.salary_mid and jb.salary_mid:
        salary_match = min(ja.salary_mid, jb.salary_mid)/max(ja.salary_mid, jb.salary_mid)
    combined = (0.30*title_j + 0.10*title_e + 0.20*company
                + 0.30*desc_c + 0.05*loc_match + 0.05*salary_match)
    return {"title_jaccard": round(title_j,4), "title_edit": round(title_e,4),
            "company": round(company,4), "description_cosine": round(desc_c,4),
            "location_match": loc_match, "salary_ratio": round(salary_match,4),
            "combined": round(combined,4)}

def find_duplicates(jobs: list[JobPosting], threshold: float = 0.80) -> dict:
    """Return clusters, merge evidence, and the canonical posting per cluster."""
    prepared = {job.job_id: _Prepared(job) for job in jobs}
    blocks: dict[str, list[JobPosting]] = defaultdict(list)
    for job in jobs:
        for key in _blocking_keys(job):
            blocks[key].append(job)
    uf = UnionFind()
    for job in jobs:
        uf.find(job.job_id)
    compared: set[tuple[str,str]] = set()
    merges = []
    for key in sorted(blocks):
        members = sorted(blocks[key], key=lambda j: j.job_id)
        for i in range(len(members)):
            for j in range(i+1, len(members)):
                a, b = members[i], members[j]
                pair = (a.job_id, b.job_id)
                if pair in compared:
                    continue
                compared.add(pair)
                # hard gate: different companies are different employers,
                # however similar the boilerplate description reads
                sim = _fast_similarity(prepared[a.job_id], prepared[b.job_id])
                if sim["company"] < 0.5:
                    continue
                # anti-chaining gate: a repost keeps near-identical body text;
                # boilerplate cousins at the same employer do not merge
                if sim["combined"] >= threshold and sim.get("description_cosine", 0) >= 0.90:
                    uf.union(a.job_id, b.job_id)
                    merges.append({"a": a.job_id, "b": b.job_id, "evidence": sim})
    clusters: dict[str, list[JobPosting]] = defaultdict(list)
    for job in jobs:
        clusters[uf.find(job.job_id)].append(job)
    cluster_list = []
    canonical_ids = []
    for root in sorted(clusters):
        members = sorted(clusters[root], key=lambda j: (j.posted_day, j.job_id))
        canonical = max(members, key=lambda j: (len(j.description),
                                                bool(j.salary_mid), -j.posted_day))
        canonical_ids.append(canonical.job_id)
        if len(members) > 1:
            cluster_list.append({
                "canonical_id": canonical.job_id,
                "member_ids": [m.job_id for m in members],
                "size": len(members),
                "sources": sorted({m.source for m in members}),
                "title": canonical.title, "company": canonical.company,
            })
    return {"n_input": len(jobs), "n_canonical": len(canonical_ids),
            "n_duplicate_postings": len(jobs)-len(canonical_ids),
            "duplicate_rate": round((len(jobs)-len(canonical_ids))/len(jobs),4) if jobs else 0.0,
            "pairs_compared": len(compared), "merges": merges,
            "clusters": sorted(cluster_list, key=lambda c: c["canonical_id"]),
            "canonical_ids": sorted(canonical_ids)}

def dedup_evaluation(jobs: list[JobPosting], result: dict) -> dict:
    """Pairwise precision/recall against labeled duplicate_of ground truth."""
    truth_pairs, pred_pairs = set(), set()
    by_id = {j.job_id: j for j in jobs}
    # ground-truth groups: root = duplicate_of chain head
    def root_of(job):
        seen = set()
        while job.duplicate_of and job.duplicate_of in by_id and job.job_id not in seen:
            seen.add(job.job_id); job = by_id[job.duplicate_of]
        return job.job_id
    groups: dict[str, list[str]] = defaultdict(list)
    for job in jobs:
        groups[root_of(job)].append(job.job_id)
    for members in groups.values():
        m = sorted(members)
        for i in range(len(m)):
            for j in range(i+1, len(m)):
                truth_pairs.add((m[i], m[j]))
    for cluster in result["clusters"]:
        m = sorted(cluster["member_ids"])
        for i in range(len(m)):
            for j in range(i+1, len(m)):
                pred_pairs.add((m[i], m[j]))
    tp = len(truth_pairs & pred_pairs)
    prec = tp/len(pred_pairs) if pred_pairs else 1.0
    rec = tp/len(truth_pairs) if truth_pairs else 1.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return {"pairwise_precision": round(prec,4), "pairwise_recall": round(rec,4),
            "pairwise_f1": round(f1,4), "truth_pairs": len(truth_pairs),
            "predicted_pairs": len(pred_pairs)}
