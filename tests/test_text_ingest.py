from lmi.text import tokenize, normalize_company, normalize_title, levenshtein, jaccard
from lmi.ingest import parse_salary, ingest_records, ingest_jsonl, validate_record, IngestError
import pytest

def test_tokenize_removes_stopwords_and_keeps_skills():
    toks = tokenize("The Python and SQL role for the team")
    assert "python" in toks and "sql" in toks and "the" not in toks

def test_normalize_company_strips_suffix():
    assert normalize_company("Northwind Retail, Inc.") == "northwind retail"
    assert normalize_company("Acme LLC") == "acme"

def test_normalize_title_expands_abbreviations():
    assert normalize_title("Sr. Ops Mgr") == "senior operations manager"

def test_levenshtein_and_jaccard():
    assert levenshtein("kitten", "sitting") == 3
    assert jaccard({1,2}, {2,3}) == pytest.approx(1/3)
    assert jaccard(set(), set()) == 1.0

@pytest.mark.parametrize("raw,expected", [
    ("$95,000-$125,000", (95000, 125000)),
    ("95k-125k", (95000, 125000)),
    ("$55/hr", (55*2080, 55*2080)),
    (110000, (110000, 110000)),
    (None, (None, None)),
    ("competitive", (None, None)),
])
def test_parse_salary(raw, expected):
    assert parse_salary(raw) == expected

def _record(**over):
    base = {"job_id": "x1", "title": "Data Scientist", "company": "Beacon Software",
            "location": "Remote - US",
            "description": "Beacon Software builds models with python and sql daily.",
            "salary": "$110,000-$130,000"}
    base.update(over); return base

def test_validate_and_fingerprint():
    job = validate_record(_record())
    assert job.salary_mid == 120000
    assert len(job.fingerprint) == 16

def test_validate_rejects_thin_description():
    with pytest.raises(IngestError):
        validate_record(_record(description="short"))

def test_ingest_quarantines_bad_and_duplicate_ids():
    result = ingest_records([_record(), _record(), _record(job_id="x2", title="")])
    assert len(result.accepted) == 1
    assert len(result.quarantined) == 2
    assert 0 < result.acceptance_rate < 1

def test_ingest_jsonl_counts_invalid_json():
    import json
    text = json.dumps(_record()) + "\n{not json}\n"
    result = ingest_jsonl(text)
    assert len(result.accepted) == 1 and len(result.quarantined) == 1
