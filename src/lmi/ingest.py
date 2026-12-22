"""Job-posting ingestion: validation, normalization, provenance.

Every record that enters the system is checked field by field. Bad records
are quarantined with a reason instead of silently dropped or silently kept --
the same receipt discipline a verified-jobs product needs in production.
"""
from __future__ import annotations
import csv, hashlib, io, json, re
from dataclasses import dataclass, field, asdict
from .text import normalize_company, normalize_title, normalize_text

SALARY_RE = re.compile(r"\$?\s*([\d,]+(?:\.\d+)?)\s*([kK])?")
HOURLY_HINT = re.compile(r"(/hr|per hour|hourly)", re.I)

@dataclass
class JobPosting:
    job_id: str
    title: str
    company: str
    location: str
    description: str
    source: str = "fictional-board"
    posted_day: int = 0
    salary_min: float | None = None
    salary_max: float | None = None
    remote: bool = False
    seniority: str = "mid"
    category: str = "unknown"          # labeled ground truth (fictional data)
    is_fake: bool = False              # labeled ground truth (fictional data)
    duplicate_of: str | None = None    # labeled ground truth (fictional data)
    skills_labeled: list[str] = field(default_factory=list)
    contact_email: str = ""
    apply_url: str = ""

    @property
    def salary_mid(self) -> float | None:
        vals = [v for v in (self.salary_min, self.salary_max) if v]
        return sum(vals)/len(vals) if vals else None

    @property
    def norm_company(self) -> str:
        return normalize_company(self.company)

    @property
    def norm_title(self) -> str:
        return normalize_title(self.title)

    @property
    def fingerprint(self) -> str:
        raw = f"{self.norm_company}|{self.norm_title}|{normalize_text(self.location)}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def text_blob(self) -> str:
        return f"{self.title}. {self.description}"

    def to_dict(self) -> dict:
        return asdict(self)

class IngestError(ValueError):
    pass

def parse_salary(value) -> tuple[float | None, float | None]:
    """Parse '$95,000-$125,000', '95k-125k', '$55/hr', 110000, None."""
    if value is None or value == "":
        return None, None
    if isinstance(value, (int, float)):
        return float(value), float(value)
    text = str(value)
    nums = []
    for amount, k in SALARY_RE.findall(text):
        try:
            v = float(amount.replace(",", ""))
        except ValueError:
            continue
        if k:
            v *= 1000
        nums.append(v)
    nums = [n for n in nums if n > 0]
    if not nums:
        return None, None
    if HOURLY_HINT.search(text) and max(nums) < 500:
        nums = [n * 2080 for n in nums]   # annualize full-time hours
    elif max(nums) < 1000 and not HOURLY_HINT.search(text):
        nums = [n * 1000 for n in nums]   # bare '95-125' means thousands
    lo, hi = min(nums), max(nums)
    return lo, hi

def validate_record(raw: dict, index: int = 0) -> JobPosting:
    if not isinstance(raw, dict):
        raise IngestError(f"record {index}: not an object")
    title = str(raw.get("title", "")).strip()
    company = str(raw.get("company", "")).strip()
    description = str(raw.get("description", "")).strip()
    if len(title) < 3:
        raise IngestError(f"record {index}: missing/short title")
    if len(company) < 2:
        raise IngestError(f"record {index}: missing company")
    if len(description) < 20:
        raise IngestError(f"record {index}: description too short to verify")
    salary_min, salary_max = parse_salary(raw.get("salary", raw.get("salary_min")))
    if raw.get("salary_max") is not None and salary_min is not None:
        _, salary_max = parse_salary(raw.get("salary_max"))
    if salary_min and not (10_000 <= salary_min <= 2_000_000):
        raise IngestError(f"record {index}: implausible salary {salary_min}")
    job_id = str(raw.get("job_id") or f"job-{index:05d}")
    return JobPosting(
        job_id=job_id, title=title, company=company,
        location=str(raw.get("location", "Remote")).strip() or "Remote",
        description=description,
        source=str(raw.get("source", "fictional-board")),
        posted_day=int(raw.get("posted_day", 0) or 0),
        salary_min=salary_min, salary_max=salary_max,
        remote=bool(raw.get("remote", "remote" in str(raw.get("location","")).lower())),
        seniority=str(raw.get("seniority", "mid")).lower(),
        category=str(raw.get("category", "unknown")),
        is_fake=bool(raw.get("is_fake", False)),
        duplicate_of=raw.get("duplicate_of"),
        skills_labeled=list(raw.get("skills_labeled", [])),
        contact_email=str(raw.get("contact_email", "")),
        apply_url=str(raw.get("apply_url", "")),
    )

@dataclass
class IngestResult:
    accepted: list[JobPosting]
    quarantined: list[dict]

    @property
    def acceptance_rate(self) -> float:
        total = len(self.accepted) + len(self.quarantined)
        return len(self.accepted)/total if total else 0.0

def ingest_records(raw_records) -> IngestResult:
    accepted, quarantined, seen_ids = [], [], set()
    for i, raw in enumerate(raw_records):
        try:
            job = validate_record(raw, i)
        except IngestError as exc:
            quarantined.append({"index": i, "reason": str(exc)})
            continue
        if job.job_id in seen_ids:
            quarantined.append({"index": i, "reason": f"duplicate job_id {job.job_id}"})
            continue
        seen_ids.add(job.job_id)
        accepted.append(job)
    return IngestResult(accepted, quarantined)

def ingest_jsonl(text: str) -> IngestResult:
    records, bad = [], []
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            bad.append({"index": i, "reason": f"invalid json: {exc.msg}"})
    result = ingest_records(records)
    result.quarantined.extend(bad)
    return result

def ingest_csv(text: str) -> IngestResult:
    reader = csv.DictReader(io.StringIO(text))
    return ingest_records(list(reader))

def provenance_report(jobs: list[JobPosting]) -> dict:
    from collections import Counter
    return {
        "n_jobs": len(jobs),
        "sources": dict(sorted(Counter(j.source for j in jobs).items())),
        "categories": dict(sorted(Counter(j.category for j in jobs).items())),
        "with_salary": sum(1 for j in jobs if j.salary_mid),
        "remote_share": round(sum(j.remote for j in jobs)/len(jobs), 4) if jobs else 0.0,
        "posted_day_range": [min((j.posted_day for j in jobs), default=0),
                             max((j.posted_day for j in jobs), default=0)],
    }
