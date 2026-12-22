"""Binary logistic regression from scratch: full-batch gradient descent,
L2 penalty, feature standardization for dense inputs, sparse-dict support.
Used for fake-posting detection and as a second opinion beside Naive Bayes.
"""
from __future__ import annotations
import math, random

def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0/(1.0+math.exp(-z))
    e = math.exp(z)
    return e/(1.0+e)

class LogisticRegression:
    def __init__(self, lr: float = 0.35, epochs: int = 350, l2: float = 0.01, seed: int = 42):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.weights: dict[str, float] = {}
        self.bias = 0.0
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.loss_history: list[float] = []
        self.feature_names: list[str] = []

    def _standardize_fit(self, X):
        self.feature_names = sorted({k for x in X for k in x})
        n = len(X)
        for name in self.feature_names:
            vals = [x.get(name, 0.0) for x in X]
            mean = sum(vals)/n
            var = sum((v-mean)**2 for v in vals)/n
            self.means[name] = mean
            self.stds[name] = math.sqrt(var) or 1.0

    def _row(self, x) -> dict[str, float]:
        return {name: (x.get(name, 0.0)-self.means[name])/self.stds[name]
                for name in self.feature_names}

    def fit(self, X: list[dict[str, float]], y: list[int]) -> "LogisticRegression":
        if not X or len(X) != len(y):
            raise ValueError("aligned non-empty X/y required")
        self._standardize_fit(X)
        rows = [self._row(x) for x in X]
        rng = random.Random(self.seed)
        self.weights = {name: rng.uniform(-0.01, 0.01) for name in self.feature_names}
        self.bias = 0.0
        n = len(rows)
        for epoch in range(self.epochs):
            grad_w = {name: 0.0 for name in self.feature_names}
            grad_b = 0.0
            loss = 0.0
            for row, label in zip(rows, y):
                z = self.bias + sum(self.weights[k]*v for k, v in row.items())
                p = sigmoid(z)
                err = p - label
                for k, v in row.items():
                    grad_w[k] += err * v
                grad_b += err
                pc = min(max(p, 1e-12), 1-1e-12)
                loss += -(label*math.log(pc) + (1-label)*math.log(1-pc))
            step = self.lr / (1 + epoch*0.01)   # gentle decay, deterministic
            for k in self.feature_names:
                grad = grad_w[k]/n + self.l2*self.weights[k]
                self.weights[k] -= step*grad
            self.bias -= step*grad_b/n
            if epoch % 25 == 0 or epoch == self.epochs-1:
                self.loss_history.append(round(loss/n, 6))
        return self

    def predict_proba_one(self, x: dict[str, float]) -> float:
        row = self._row(x)
        return sigmoid(self.bias + sum(self.weights.get(k,0.0)*v for k, v in row.items()))

    def predict_proba(self, X) -> list[float]:
        return [self.predict_proba_one(x) for x in X]

    def predict(self, X, threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def coefficients(self) -> list[dict]:
        rows = [{"feature": k, "weight": round(w, 4),
                 "odds_ratio_per_sd": round(math.exp(w), 4)}
                for k, w in self.weights.items()]
        return sorted(rows, key=lambda r: (-abs(r["weight"]), r["feature"]))
