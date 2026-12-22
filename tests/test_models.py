import math
from lmi.tfidf import TfidfVectorizer, sparse_cosine
from lmi.naive_bayes import MultinomialNB
from lmi.logistic import LogisticRegression, sigmoid
from lmi.salary import RidgeRegressor, solve_linear
from lmi.forecast import HoltWinters, AutoRegressive, seasonal_naive, rolling_origin_backtest
from lmi.metrics import roc_auc, accuracy, r2, quantile

DOCS = ["python sql machine learning models", "python statistics experiments sql",
        "store operations inventory shrink teams", "operations p&l inventory sales teams",
        "python dashboards sql reporting", "retail operations hiring customer experience"]
LABELS = ["data", "data", "ops", "ops", "data", "ops"]

def test_tfidf_vocabulary_and_norm():
    vec = TfidfVectorizer(min_df=1, ngram_max=1)
    X = vec.fit_transform(DOCS)
    assert "python" in vec.vocabulary
    for row in X:
        norm = math.sqrt(sum(v*v for v in row.values()))
        assert norm == 0 or abs(norm-1) < 1e-9

def test_tfidf_cosine_self_is_one():
    vec = TfidfVectorizer(min_df=1, ngram_max=1).fit(DOCS)
    a = vec.transform_one(DOCS[0])
    assert sparse_cosine(a, a) > 0.999

def test_naive_bayes_learns_and_explains():
    vec = TfidfVectorizer(min_df=1, ngram_max=1)
    X = vec.fit_transform(DOCS)
    nb = MultinomialNB().fit(X, LABELS)
    assert nb.predict_one(vec.transform_one("python sql models")) == "data"
    assert nb.predict_one(vec.transform_one("inventory store operations")) == "ops"
    probs = nb.predict_proba_one(X[0])
    assert abs(sum(probs.values())-1) < 1e-9
    explanation = nb.explain_one(X[0])
    assert explanation["predicted"] in LABELS
    assert explanation["evidence_terms"]

def test_logistic_separates_and_loss_falls():
    X = [{"a": float(i), "b": 0.0} for i in range(-10, 11)]
    y = [1 if i > 0 else 0 for i in range(-10, 11)]
    model = LogisticRegression(epochs=300).fit(X, y)
    assert accuracy(y, model.predict(X)) >= 0.95
    assert model.loss_history[-1] < model.loss_history[0]
    assert sigmoid(0) == 0.5 and sigmoid(50) > 0.999

def test_solve_linear_exact():
    x = solve_linear([[2.0, 0.0], [0.0, 4.0]], [6.0, 8.0])
    assert x == [3.0, 2.0]

def test_ridge_recovers_signal():
    X = [{"x": float(i)} for i in range(50)]
    y = [100.0 + 5.0*i for i in range(50)]
    model = RidgeRegressor(lam=0.01).fit(X, y)
    assert r2(y, model.predict(X)) > 0.99

def test_forecasters_on_seasonal_series():
    series = [10 + 0.1*t + (5 if t % 7 in (1,2,3) else 0) for t in range(140)]
    assert len(seasonal_naive(series, 14)) == 14
    hw = HoltWinters().fit(series).forecast(14, start_index=len(series))
    assert all(v > 0 for v in hw)
    ar = AutoRegressive().fit(series).forecast(series, 14)
    assert all(v > 0 for v in ar)
    backtest = rolling_origin_backtest(series, horizon=14, origins=3)
    assert backtest["best_by_mae"] in backtest["methods"]
    assert backtest["methods"][backtest["best_by_mae"]]["mae"] < 4

def test_metrics_known_values():
    assert roc_auc([0,0,1,1], [0.1,0.2,0.8,0.9]) == 1.0
    assert roc_auc([0,1], [0.5,0.5]) == 0.5
    assert quantile([1,2,3,4], 0.5) == 2.5
