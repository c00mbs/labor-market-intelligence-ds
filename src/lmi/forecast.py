"""Labor-demand time-series forecasting from scratch.

Three honest baselines compete under rolling-origin backtesting:
seasonal-naive, Holt-Winters exponential smoothing (additive trend +
additive seasonality), and an autoregressive ridge model on lags.
The winner is chosen by backtest error, never by eyeballing the future.
"""
from __future__ import annotations
import math
from .metrics import mae, mape, rmse
from .salary import solve_linear

def seasonal_naive(series, horizon, season=7):
    out = []
    for h in range(horizon):
        idx = len(series) - season + (h % season)
        out.append(series[idx] if idx >= 0 else series[-1])
    return out

class HoltWinters:
    def __init__(self, season=7, alpha=0.35, beta=0.08, gamma=0.25):
        self.season, self.alpha, self.beta, self.gamma = season, alpha, beta, gamma
        self.level = self.trend = 0.0
        self.seasonal: list[float] = []

    def fit(self, series):
        s = self.season
        if len(series) < 2*s:
            self.level = sum(series)/len(series); self.trend = 0.0
            self.seasonal = [0.0]*s
            return self
        first = sum(series[:s])/s; second = sum(series[s:2*s])/s
        self.level, self.trend = first, (second-first)/s
        self.seasonal = [series[i]-first for i in range(s)]
        for t, value in enumerate(series):
            idx = t % s
            prev_level = self.level
            self.level = (self.alpha*(value-self.seasonal[idx])
                          + (1-self.alpha)*(self.level+self.trend))
            self.trend = self.beta*(self.level-prev_level) + (1-self.beta)*self.trend
            self.seasonal[idx] = (self.gamma*(value-self.level)
                                  + (1-self.gamma)*self.seasonal[idx])
        return self

    def forecast(self, horizon, start_index=None):
        # seasonal phase continues from the end of the fitted series; the
        # caller passes start_index=len(series) for correct alignment
        start = start_index if start_index is not None else 0
        return [max(0.0, self.level + (h+1)*self.trend
                    + self.seasonal[(start+h) % self.season])
                for h in range(horizon)]

class AutoRegressive:
    """AR(p) with weekly lag, fit by ridge normal equations."""
    def __init__(self, lags=(1,2,3,7,14), lam=1.0):
        self.lags, self.lam = lags, lam
        self.coef: list[float] = []
        self.intercept = 0.0

    def _design(self, series, t):
        return [series[t-lag] for lag in self.lags]

    def fit(self, series):
        start = max(self.lags)
        rows = [self._design(series, t) for t in range(start, len(series))]
        targets = [series[t] for t in range(start, len(series))]
        p = len(self.lags)
        means = [sum(r[i] for r in rows)/len(rows) for i in range(p)]
        y_mean = sum(targets)/len(targets)
        A = [[0.0]*p for _ in range(p)]; b = [0.0]*p
        for row, target in zip(rows, targets):
            centered = [row[i]-means[i] for i in range(p)]
            for i in range(p):
                b[i] += centered[i]*(target-y_mean)
                for j in range(p):
                    A[i][j] += centered[i]*centered[j]
        for i in range(p):
            A[i][i] += self.lam
        self.coef = solve_linear(A, b)
        self.intercept = y_mean - sum(c*m for c, m in zip(self.coef, means))
        return self

    def forecast(self, series, horizon):
        history = list(series); out = []
        for _ in range(horizon):
            t = len(history)
            value = self.intercept + sum(
                c*history[t-lag] for c, lag in zip(self.coef, self.lags))
            value = max(0.0, value)
            out.append(value); history.append(value)
        return out

def _method_forecast(name, train, horizon):
    if name == "seasonal_naive":
        return seasonal_naive(train, horizon)
    if name == "holt_winters":
        return HoltWinters().fit(train).forecast(horizon, start_index=len(train))
    if name == "autoregressive":
        return AutoRegressive().fit(train).forecast(train, horizon)
    raise ValueError(name)

def rolling_origin_backtest(series, horizon=14, origins=4, min_train=56):
    methods = ["seasonal_naive", "holt_winters", "autoregressive"]
    errors = {m: {"mae": [], "rmse": [], "mape": []} for m in methods}
    cuts = []
    latest = len(series)-horizon
    for k in range(origins):
        cut = latest - k*horizon
        if cut >= min_train:
            cuts.append(cut)
    for cut in sorted(cuts):
        train, truth = series[:cut], series[cut:cut+horizon]
        for method in methods:
            pred = _method_forecast(method, train, horizon)
            errors[method]["mae"].append(mae(truth, pred))
            errors[method]["rmse"].append(rmse(truth, pred))
            errors[method]["mape"].append(mape(truth, pred))
    summary = {}
    for method in methods:
        summary[method] = {metric: round(sum(vals)/len(vals),4) if vals else None
                           for metric, vals in errors[method].items()}
    best = min(methods, key=lambda m: summary[m]["mae"] if summary[m]["mae"] is not None else 1e18)
    return {"horizon_days": horizon, "origins": len(cuts),
            "methods": summary, "best_by_mae": best}

def forecast_demand(series, horizon=28):
    backtest = rolling_origin_backtest(series)
    best = backtest["best_by_mae"]
    point = _method_forecast(best, series, horizon)
    # interval from backtest MAE: honest, simple, labeled as approximate
    margin = 1.28*(backtest["methods"][best]["mae"] or 0)
    return {"method": best, "backtest": backtest,
            "horizon_days": horizon,
            "point_forecast": [round(v,2) for v in point],
            "lower_approx_80": [round(max(0.0, v-margin),2) for v in point],
            "upper_approx_80": [round(v+margin,2) for v in point],
            "recent_7d_mean": round(sum(series[-7:])/7,2) if len(series)>=7 else None,
            "prior_7d_mean": round(sum(series[-14:-7])/7,2) if len(series)>=14 else None}
