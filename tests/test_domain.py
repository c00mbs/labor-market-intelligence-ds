from lmi.data_gen import generate_jobs, demand_series
from lmi.dedup import find_duplicates, dedup_evaluation, pair_similarity
from lmi.skills import extract_skills, skill_names, skill_gap, extraction_evaluation
from lmi.anomaly import FakeJobDetector, fired_flags, red_flag_features
from lmi.salary import ConformalSalaryModel
from lmi.fairness import slice_classification, region_of

JOBS = generate_jobs(n=500, seed=7)

def test_generator_is_deterministic_and_labeled():
    again = generate_jobs(n=500, seed=7)
    assert [j.job_id for j in JOBS] == [j.job_id for j in again]
    assert any(j.is_fake for j in JOBS)
    assert any(j.duplicate_of for j in JOBS)
    assert all(j.skills_labeled for j in JOBS if not j.is_fake)

def test_dedup_finds_injected_duplicates():
    result = find_duplicates(JOBS)
    ev = dedup_evaluation(JOBS, result)
    assert result["n_canonical"] < result["n_input"]
    assert ev["pairwise_recall"] >= 0.7
    assert ev["pairwise_precision"] >= 0.7

def test_pair_similarity_identical_is_high():
    job = next(j for j in JOBS if not j.is_fake)
    assert pair_similarity(job, job)["combined"] > 0.95

def test_skill_extraction_with_evidence_and_proficiency():
    found = extract_skills("Expert in python with 7+ years of sql and dashboards.")
    names = [f["skill"] for f in found]
    assert "python" in names and "sql" in names and "data visualization" in names
    assert all(f["matched_phrase"] for f in found)

def test_skill_extraction_evaluation_reasonable():
    ev = extraction_evaluation([j for j in JOBS if not j.is_fake])
    assert ev["f1"] >= 0.75

def test_skill_gap():
    gap = skill_gap(["python"], ["python", "sql"])
    assert gap["missing"] == ["sql"] and gap["coverage"] == 0.5

def test_fake_detector_flags_scam_language():
    fake = next(j for j in JOBS if j.is_fake)
    flags = fired_flags(fake)
    assert len(flags) >= 3
    assert red_flag_features(fake)["scam_phrase_count"] >= 1

def test_fake_detector_learns():
    train, test = JOBS[:350], JOBS[350:]
    detector = FakeJobDetector().fit(train)
    ev = detector.evaluate(test)
    assert ev["roc_auc"] >= 0.9
    assert ev["fake_recall"] >= 0.8

def test_conformal_interval_contains_point_and_covers():
    real = [j for j in JOBS if not j.is_fake and not j.duplicate_of]
    model = ConformalSalaryModel(alpha=0.10).fit(real[:200], real[200:280])
    interval = model.predict_interval(real[300])
    assert interval["lower_usd"] <= interval["point_estimate_usd"] <= interval["upper_usd"]
    ev = model.evaluate(real[280:])
    assert 0.7 <= ev["empirical_coverage"] <= 1.0
    assert ev["r2"] > 0.4

def test_demand_series_excludes_fakes_and_dupes():
    series = demand_series(JOBS)
    expected = sum(1 for j in JOBS if not j.is_fake and not j.duplicate_of)
    assert sum(series) == expected
    assert len(series) == 180

def test_fairness_slice_gap():
    jobs = [j for j in JOBS if not j.is_fake][:100]
    y = [1]*len(jobs); pred = [1]*len(jobs)
    out = slice_classification(jobs, y, pred, lambda j: "remote" if j.remote else "on-site")
    assert out["accuracy_gap_max_min"] == 0.0
    assert region_of(jobs[0])
