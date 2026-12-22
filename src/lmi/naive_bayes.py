"""Multinomial Naive Bayes over TF-IDF / count features, from scratch.

Log-space throughout; Laplace smoothing; calibrated-ish probabilities via
softmax over joint log-likelihoods. Also exposes per-class top terms so a
human can audit *why* a posting was routed to a category -- receipts, not
just a label.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict

class MultinomialNB:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.classes: list[str] = []
        self.class_log_prior: dict[str, float] = {}
        self.feature_log_prob: dict[str, dict[str, float]] = {}
        self.vocabulary: set[str] = set()

    def fit(self, X: list[dict[str, float]], y: list[str]) -> "MultinomialNB":
        if len(X) != len(y) or not X:
            raise ValueError("X and y must be non-empty and aligned")
        self.classes = sorted(set(y))
        self.vocabulary = set().union(*(x.keys() for x in X)) if X else set()
        class_counts = Counter(y)
        n = len(y)
        self.class_log_prior = {c: math.log(class_counts[c]/n) for c in self.classes}
        feat_counts: dict[str, Counter] = {c: Counter() for c in self.classes}
        totals: Counter = Counter()
        for vec, label in zip(X, y):
            for term, value in vec.items():
                feat_counts[label][term] += value
                totals[label] += value
        v = len(self.vocabulary)
        self.feature_log_prob = {}
        for c in self.classes:
            denom = totals[c] + self.alpha * v
            self.feature_log_prob[c] = {
                term: math.log((feat_counts[c].get(term, 0.0) + self.alpha) / denom)
                for term in self.vocabulary
            }
        return self

    def _joint_log_likelihood(self, vec: dict[str, float]) -> dict[str, float]:
        out = {}
        for c in self.classes:
            total = self.class_log_prior[c]
            flp = self.feature_log_prob[c]
            for term, value in vec.items():
                if term in flp:
                    total += value * flp[term]
            out[c] = total
        return out

    def predict_proba_one(self, vec: dict[str, float]) -> dict[str, float]:
        jll = self._joint_log_likelihood(vec)
        peak = max(jll.values())
        exps = {c: math.exp(v - peak) for c, v in jll.items()}
        total = sum(exps.values()) or 1.0
        return {c: exps[c]/total for c in self.classes}

    def predict_one(self, vec: dict[str, float]) -> str:
        probs = self.predict_proba_one(vec)
        return max(sorted(probs), key=lambda c: probs[c])

    def predict(self, X) -> list[str]:
        return [self.predict_one(x) for x in X]

    def predict_proba(self, X) -> list[dict[str, float]]:
        return [self.predict_proba_one(x) for x in X]

    def explain_one(self, vec: dict[str, float], k: int = 6) -> dict:
        """Evidence terms pushing toward the predicted class vs runner-up."""
        probs = self.predict_proba_one(vec)
        ranked = sorted(probs.items(), key=lambda x: (-x[1], x[0]))
        best, runner = ranked[0][0], ranked[1][0] if len(ranked) > 1 else ranked[0][0]
        contributions = []
        for term, value in vec.items():
            if term in self.vocabulary:
                delta = value * (self.feature_log_prob[best][term]
                                 - self.feature_log_prob[runner][term])
                contributions.append((term, delta))
        contributions.sort(key=lambda x: (-x[1], x[0]))
        return {"predicted": best, "probability": probs[best], "runner_up": runner,
                "evidence_terms": [{"term": t, "contribution": round(d, 4)}
                                   for t, d in contributions[:k] if d > 0]}

    def top_terms_per_class(self, k: int = 8) -> dict[str, list[str]]:
        out = {}
        for c in self.classes:
            others = [o for o in self.classes if o != c]
            deltas = []
            for term in self.vocabulary:
                avg_other = sum(self.feature_log_prob[o][term] for o in others)/max(len(others),1)
                deltas.append((term, self.feature_log_prob[c][term] - avg_other))
            deltas.sort(key=lambda x: (-x[1], x[0]))
            out[c] = [t for t, _ in deltas[:k]]
        return out
