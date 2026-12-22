"""End-to-end labor-market intelligence pipeline.

Ingest -> deduplicate -> classify category (TF-IDF + Naive Bayes, with a
logistic second opinion on fake detection) -> extract skills -> salary with
conformal intervals -> fake-posting detection -> demand forecast ->
slice fairness. Every stage reports measured metrics on held-out labeled
fictional data. Deterministic: same seed, same numbers, every run.
"""
from __future__ import annotations
import random
from .anomaly import FakeJobDetector, isolation_style_outliers
from .data_gen import demand_series, generate_jobs, salary_by_category
from .dedup import dedup_evaluation, find_duplicates
from .fairness import fairness_report
from .forecast import forecast_demand
from .ingest import ingest_records, provenance_report
from .metrics import classification_report, round_floats, stratified_split
from .naive_bayes import MultinomialNB
from .salary import ConformalSalaryModel, job_features
from .skills import extraction_evaluation, skill_demand
from .tfidf import TfidfVectorizer

def run_pipeline(n_jobs: int = 1200, seed: int = 42) -> dict:
    raw_jobs = generate_jobs(n=n_jobs, seed=seed)
    ingest = ingest_records([j.to_dict() for j in raw_jobs])
    jobs = ingest.accepted
    real_jobs = [j for j in jobs if not j.is_fake]
    canonical_pool = [j for j in jobs]  # dedup sees everything, as production would

    # --- entity resolution -------------------------------------------------
    dedup = find_duplicates(canonical_pool)
    dedup_eval = dedup_evaluation(canonical_pool, dedup)
    canonical_ids = set(dedup["canonical_ids"])
    canonical = [j for j in jobs if j.job_id in canonical_ids]
    canonical_real = [j for j in canonical if not j.is_fake]

    # --- category classification: TF-IDF + Naive Bayes ---------------------
    train, test = stratified_split(canonical_real, lambda j: j.category,
                                   test_frac=0.25, seed=seed)
    vectorizer = TfidfVectorizer(max_features=3000, min_df=2, ngram_max=2)
    X_train = vectorizer.fit_transform([j.text_blob() for j in train])
    X_test = vectorizer.transform([j.text_blob() for j in test])
    nb = MultinomialNB(alpha=0.5).fit(X_train, [j.category for j in train])
    y_true = [j.category for j in test]
    y_pred = nb.predict(X_test)
    category_report = classification_report(y_true, y_pred)
    example_explanation = nb.explain_one(X_test[0])

    # --- skill extraction ---------------------------------------------------
    skill_eval = extraction_evaluation(canonical_real)
    demand = skill_demand(canonical_real)[:12]

    # --- salary: ridge + split conformal ------------------------------------
    salary_jobs = [j for j in canonical_real if j.salary_mid]
    rng = random.Random(seed)
    shuffled = list(salary_jobs); rng.shuffle(shuffled)
    n = len(shuffled)
    s_train, s_calib, s_test = shuffled[:int(n*0.6)], shuffled[int(n*0.6):int(n*0.8)], shuffled[int(n*0.8):]
    salary_model = ConformalSalaryModel(lam=10.0, alpha=0.10).fit(s_train, s_calib)
    salary_eval = salary_model.evaluate(s_test)
    salary_pred = [salary_model.model.predict_one(job_features(j, salary_model.categories))
                   for j in s_test]

    # --- fake-posting detection ---------------------------------------------
    fake_train, fake_test = stratified_split(canonical, lambda j: j.is_fake,
                                             test_frac=0.3, seed=seed)
    detector = FakeJobDetector().fit(fake_train)
    fake_eval = detector.evaluate(fake_test)
    fake_pred = [1 if detector.predict_one(j)["fake_probability"] >= 0.5 else 0
                 for j in fake_test]
    outliers = isolation_style_outliers(canonical, top_k=10)
    outlier_fake_share = (sum(1 for o in outliers if o["is_fake_labeled"])
                          / len(outliers)) if outliers else 0.0

    # --- demand forecasting (verified postings only) -------------------------
    series = demand_series(jobs)
    forecast = forecast_demand(series, horizon=28)
    category_forecasts = {}
    for cat in sorted({j.category for j in canonical_real}):
        cat_series = demand_series(jobs, category=cat)
        fc = forecast_demand(cat_series, horizon=14)
        category_forecasts[cat] = {"method": fc["method"],
                                   "recent_7d_mean": fc["recent_7d_mean"],
                                   "prior_7d_mean": fc["prior_7d_mean"],
                                   "next_14d_total": round(sum(fc["point_forecast"]),1)}

    # --- fairness slices ------------------------------------------------------
    fairness = fairness_report(
        test, [1 if c == "data_science" else 0 for c in y_true],
        [1 if c == "data_science" else 0 for c in y_pred],
        fake_test, [1 if j.is_fake else 0 for j in fake_test], fake_pred,
        s_test, [j.salary_mid for j in s_test], salary_pred)

    results = {
        "dataset": {
            "kind": "fictional, template-generated, labeled by construction",
            "seed": seed, "n_generated": n_jobs,
            "ingest_accepted": len(ingest.accepted),
            "ingest_quarantined": len(ingest.quarantined),
            "provenance": provenance_report(jobs),
            "salary_by_category": salary_by_category(canonical_real),
        },
        "deduplication": {k: dedup[k] for k in
                          ("n_input","n_canonical","n_duplicate_postings",
                           "duplicate_rate","pairs_compared")},
        "deduplication_evaluation": dedup_eval,
        "category_classification": {
            "model": "TF-IDF (uni+bigram, sublinear) + Multinomial Naive Bayes",
            "vocabulary_size": len(vectorizer.vocabulary),
            "train_n": len(train), "test_n": len(test),
            "accuracy": round(category_report["accuracy"],4),
            "macro_f1": round(category_report["macro"]["f1"],4),
            "weighted_f1": round(category_report["weighted_f1"],4),
            "per_class_f1": {c: round(v["f1"],4) for c, v in
                             sorted(category_report["per_class"].items())},
            "top_terms_per_class": nb.top_terms_per_class(k=6),
            "example_explanation": example_explanation,
        },
        "skill_extraction": {k: skill_eval[k] for k in
                             ("precision","recall","f1","tp","fp","fn")},
        "skill_demand_top12": demand,
        "salary_conformal": salary_eval,
        "salary_coefficients": salary_model.model.coefficients()[:10],
        "fake_detection": fake_eval,
        "unsupervised_outliers": {"top10_fake_share": round(outlier_fake_share,4),
                                  "top10": outliers},
        "demand_forecast": forecast,
        "category_forecasts": category_forecasts,
        "fairness_slices": fairness,
    }
    return round_floats(results, 4)
