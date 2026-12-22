"""Salary regression with split-conformal prediction intervals.

Point estimates without uncertainty are how candidates get lowballed. Ridge
regression (normal equations, Gaussian elimination with partial pivoting,
all from scratch) gives the estimate; split conformal calibration on a
held-out set gives an interval with a finite-sample coverage guarantee
under exchangeability -- stated plainly, with its limits, in docs/.
"""
from __future__ import annotations
import math
from .metrics import quantile, coverage, mean_interval_width, regression_report
from .skills import extract_skills

SENIORITY_LEVEL = {"entry": 0, "junior": 1, "mid": 2, "senior": 3, "lead": 4, "executive": 5}
HIGH_COST = {"new york", "san francisco", "seattle", "boston", "los angeles", "remote - us"}

def job_features(job, categories: list[str]) -> dict[str, float]:
    skills = extract_skills(job.text_blob())
    feats = {
        "intercept": 1.0,
        "seniority_level": float(SENIORITY_LEVEL.get(job.seniority, 2)),
        "remote": 1.0 if job.remote else 0.0,
        "high_cost_location": 1.0 if job.location.lower() in HIGH_COST else 0.0,
        "n_skills": float(len(skills)),
        "desc_len_k": len(job.description)/1000.0,
        "title_words": float(len(job.title.split())),
    }
    for cat in categories:
        feats[f"cat:{cat}"] = 1.0 if job.category == cat else 0.0
    for fam in ("ai", "data", "operations", "leadership", "engineering"):
        feats[f"family:{fam}"] = float(sum(1 for s in skills if s["family"] == fam))
    return feats

def solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[pivot][col]) < 1e-12:
            continue
        M[col], M[pivot] = M[pivot], M[col]
        div = M[col][col]
        M[col] = [v/div for v in M[col]]
        for row in range(n):
            if row != col and M[row][col] != 0:
                factor = M[row][col]
                M[row] = [v - factor*cv for v, cv in zip(M[row], M[col])]
    return [M[i][n] for i in range(n)]

class RidgeRegressor:
    def __init__(self, lam: float = 10.0):
        self.lam = lam
        self.feature_names: list[str] = []
        self.weights: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.y_mean = 0.0

    def fit(self, X: list[dict[str, float]], y: list[float]) -> "RidgeRegressor":
        self.feature_names = sorted({k for x in X for k in x} - {"intercept"})
        n = len(X)
        for name in self.feature_names:
            vals = [x.get(name, 0.0) for x in X]
            self.means[name] = sum(vals)/n
            var = sum((v-self.means[name])**2 for v in vals)/n
            self.stds[name] = math.sqrt(var) or 1.0
        self.y_mean = sum(y)/n
        rows = [[(x.get(name,0.0)-self.means[name])/self.stds[name]
                 for name in self.feature_names] for x in X]
        p = len(self.feature_names)
        A = [[0.0]*p for _ in range(p)]; b = [0.0]*p
        for row, target in zip(rows, y):
            centered = target - self.y_mean
            for i in range(p):
                b[i] += row[i]*centered
                for j in range(p):
                    A[i][j] += row[i]*row[j]
        for i in range(p):
            A[i][i] += self.lam
        coef = solve_linear(A, b)
        self.weights = dict(zip(self.feature_names, coef))
        return self

    def predict_one(self, x: dict[str, float]) -> float:
        return self.y_mean + sum(
            self.weights[name]*(x.get(name,0.0)-self.means[name])/self.stds[name]
            for name in self.feature_names)

    def predict(self, X) -> list[float]:
        return [self.predict_one(x) for x in X]

    def coefficients(self) -> list[dict]:
        return sorted(
            [{"feature": k, "effect_per_sd_usd": round(v)} for k, v in self.weights.items()],
            key=lambda r: (-abs(r["effect_per_sd_usd"]), r["feature"]))

class ConformalSalaryModel:
    """Train / calibrate / test discipline: calibration residuals set width."""
    def __init__(self, lam: float = 10.0, alpha: float = 0.10):
        self.model = RidgeRegressor(lam=lam)
        self.alpha = alpha
        self.radius: float | None = None
        self.categories: list[str] = []

    def fit(self, train_jobs, calib_jobs) -> "ConformalSalaryModel":
        self.categories = sorted({j.category for j in train_jobs+calib_jobs})
        X = [job_features(j, self.categories) for j in train_jobs]
        y = [j.salary_mid for j in train_jobs]
        self.model.fit(X, y)
        residuals = [abs(j.salary_mid - self.model.predict_one(job_features(j, self.categories)))
                     for j in calib_jobs]
        # finite-sample conformal quantile level
        n = len(residuals)
        level = min(1.0, math.ceil((n+1)*(1-self.alpha))/n) if n else 1.0
        self.radius = quantile(residuals, level)
        return self

    def predict_interval(self, job) -> dict:
        point = self.model.predict_one(job_features(job, self.categories))
        radius = self.radius or 0.0
        return {"point_estimate_usd": round(point),
                "lower_usd": round(max(0.0, point-radius)),
                "upper_usd": round(point+radius),
                "target_coverage": 1-self.alpha}

    def evaluate(self, test_jobs) -> dict:
        y = [j.salary_mid for j in test_jobs]
        points = [self.model.predict_one(job_features(j, self.categories)) for j in test_jobs]
        lower = [p-(self.radius or 0) for p in points]
        upper = [p+(self.radius or 0) for p in points]
        report = regression_report(y, points)
        report.update({
            "conformal_target_coverage": 1-self.alpha,
            "empirical_coverage": round(coverage(y, lower, upper),4),
            "mean_interval_width_usd": round(mean_interval_width(lower, upper)),
            "radius_usd": round(self.radius or 0),
        })
        return {k: (round(v,4) if isinstance(v,float) else v) for k,v in report.items()}
