"""TF-IDF vectorizer from scratch: sublinear TF, smoothed IDF, L2 norm."""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from .text import tokenize, all_ngrams

class TfidfVectorizer:
    def __init__(self, max_features: int = 4000, min_df: int = 2, max_df_ratio: float = 0.9,
                 ngram_max: int = 2, sublinear_tf: bool = True):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.ngram_max = ngram_max
        self.sublinear_tf = sublinear_tf
        self.vocabulary: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.n_docs = 0

    def _terms(self, doc: str) -> list[str]:
        return all_ngrams(tokenize(doc), self.ngram_max)

    def fit(self, docs: list[str]) -> "TfidfVectorizer":
        df: Counter = Counter()
        for doc in docs:
            df.update(set(self._terms(doc)))
        self.n_docs = len(docs)
        max_df = self.max_df_ratio * max(self.n_docs, 1)
        kept = [(term, c) for term, c in df.items() if c >= self.min_df and c <= max_df]
        # deterministic: highest df first, alphabetical tie-break
        kept.sort(key=lambda x: (-x[1], x[0]))
        kept = kept[: self.max_features]
        kept.sort(key=lambda x: x[0])
        self.vocabulary = {term: i for i, (term, _) in enumerate(kept)}
        self.idf = {term: math.log((1 + self.n_docs) / (1 + df[term])) + 1.0
                    for term, _ in kept}
        return self

    def transform_one(self, doc: str) -> dict[str, float]:
        counts = Counter(t for t in self._terms(doc) if t in self.vocabulary)
        vec: dict[str, float] = {}
        for term, count in counts.items():
            tf = 1 + math.log(count) if self.sublinear_tf and count > 0 else float(count)
            vec[term] = tf * self.idf[term]
        norm = math.sqrt(sum(v*v for v in vec.values()))
        if norm:
            vec = {k: v/norm for k, v in vec.items()}
        return vec

    def transform(self, docs: list[str]) -> list[dict[str, float]]:
        return [self.transform_one(d) for d in docs]

    def fit_transform(self, docs):
        return self.fit(docs).transform(docs)

    def top_terms(self, doc: str, k: int = 10) -> list[tuple[str, float]]:
        vec = self.transform_one(doc)
        return sorted(vec.items(), key=lambda x: (-x[1], x[0]))[:k]

def sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v*v for v in a.values()))
    nb = math.sqrt(sum(v*v for v in b.values()))
    return dot/(na*nb) if na and nb else 0.0

def centroid(vectors: list[dict[str, float]]) -> dict[str, float]:
    acc: defaultdict[str, float] = defaultdict(float)
    for vec in vectors:
        for k, v in vec.items():
            acc[k] += v
    n = max(len(vectors), 1)
    return {k: v/n for k, v in acc.items()}
