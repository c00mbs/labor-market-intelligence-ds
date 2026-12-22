"""Labor Market Intelligence -- Data Science + NLP + ML, stdlib from scratch.

Verified-jobs intelligence on fictional labeled data: ingestion with
quarantine receipts, duplicate entity resolution, TF-IDF + Naive Bayes
category routing, auditable skill extraction, salary regression with
conformal intervals, fake-posting detection, demand forecasting, and
slice fairness evaluation. No third-party dependencies.
"""
from .job_relevance import (JobRelevanceRanker, RelevanceTriple,
                            evaluate_triples, make_triples,
                            ranking_metrics)

__version__ = "1.0.0"
__all__ = ["__version__", "JobRelevanceRanker", "RelevanceTriple",
           "evaluate_triples", "make_triples", "ranking_metrics"]
