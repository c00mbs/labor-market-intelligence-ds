import pytest

from lmi.data_gen import generate_jobs
from lmi.job_relevance import (JobRelevanceRanker, RelevanceTriple,
                               evaluate_triples, make_triples,
                               ranking_metrics)


@pytest.fixture(scope="module")
def jobs():
    return generate_jobs(n=300, seed=42)


@pytest.fixture(scope="module")
def ranker(jobs):
    return JobRelevanceRanker(jobs)


def test_rank_returns_explainable_components(ranker, jobs):
    profile = jobs[0].skills_labeled
    top = ranker.rank(profile, top_k=5)
    assert len(top) == 5
    assert top[0]["score"] >= top[-1]["score"]
    for row in top:
        assert 0.0 <= row["score"] <= 1.0
        assert "matched_skills" in row and "missing_skills" in row
        assert row["skill_coverage"] == pytest.approx(
            len(row["matched_skills"]) /
            max(len(row["matched_skills"]) + len(row["missing_skills"]), 1),
            abs=1e-4) or not (row["matched_skills"] or row["missing_skills"])


def test_rank_deterministic(ranker, jobs):
    profile = jobs[0].skills_labeled
    assert ranker.rank(profile, top_k=10) == ranker.rank(profile, top_k=10)


def test_score_unknown_job_raises(ranker):
    with pytest.raises(KeyError):
        ranker.score(["python"], "no-such-job")


def test_ranker_rejects_bad_weights(jobs):
    with pytest.raises(ValueError):
        JobRelevanceRanker(jobs, w_text=0.0, w_skill=0.0)
    with pytest.raises(ValueError):
        JobRelevanceRanker([])


def test_make_triples_labelled_and_deterministic(jobs):
    triples = make_triples(jobs, max_triples=50)
    assert triples
    assert triples == make_triples(jobs, max_triples=50)
    by_id = {j.job_id: j for j in jobs}
    for triple in triples:
        relevant = by_id[triple.relevant_id]
        distractor = by_id[triple.distractor_id]
        assert set(triple.profile_skills) == set(relevant.skills_labeled)
        assert distractor.category != relevant.category
        assert not (set(distractor.skills_labeled)
                    & set(triple.profile_skills))


def test_triple_accuracy_strong_on_labelled_data(ranker, jobs):
    report = evaluate_triples(ranker, make_triples(jobs, max_triples=100))
    assert report["n_triples"] == 100
    assert report["triple_accuracy"] >= 0.9
    assert report["mean_margin"] > 0
    assert "fictional" in report["label"]


def test_triple_validation():
    with pytest.raises(ValueError):
        RelevanceTriple((), "a", "b")
    with pytest.raises(ValueError):
        RelevanceTriple(("python",), "a", "a")


def test_ranking_metrics():
    perfect = ranking_metrics(["a", "b"], {"a"}, ks=(1, 5))
    assert perfect["recall@1"] == 1.0 and perfect["mrr"] == 1.0
    second = ranking_metrics(["b", "a"], {"a"}, ks=(1, 5))
    assert second["recall@1"] == 0.0 and second["mrr"] == 0.5
    with pytest.raises(ValueError):
        ranking_metrics(["a"], set())
