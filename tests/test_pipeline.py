from lmi.pipeline import run_pipeline

def test_pipeline_end_to_end_measured():
    r = run_pipeline(n_jobs=600, seed=42)
    assert r["dataset"]["kind"].startswith("fictional")
    assert r["category_classification"]["accuracy"] >= 0.85
    assert r["skill_extraction"]["f1"] >= 0.75
    assert r["fake_detection"]["roc_auc"] >= 0.9
    assert 0.7 <= r["salary_conformal"]["empirical_coverage"] <= 1.0
    assert r["demand_forecast"]["horizon_days"] == 28
    assert len(r["demand_forecast"]["point_forecast"]) == 28
    assert "fairness_slices" in r

def test_pipeline_deterministic():
    a = run_pipeline(n_jobs=400, seed=123)
    b = run_pipeline(n_jobs=400, seed=123)
    assert a == b
