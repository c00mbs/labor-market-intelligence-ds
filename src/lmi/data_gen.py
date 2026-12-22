"""Deterministic fictional labeled data generator.

ALL data in this repository is fictional and generated here from templates
with a fixed seed. No real postings, companies, people, or salaries are
used. Labels (category, is_fake, duplicate_of, skills_labeled) are known by
construction, which is exactly what makes honest measured evaluation
possible -- and exactly why results must not be read as real-world accuracy.
"""
from __future__ import annotations
import math, random, re
from .ingest import JobPosting

CATEGORIES = {
    "data_science": {
        "titles": ["Data Scientist", "Senior Data Scientist", "Data Analyst",
                   "Machine Learning Engineer", "Analytics Manager",
                   "Business Intelligence Analyst"],
        "base_salary": 118000,
        "skills": ["python", "sql", "machine learning", "statistics",
                   "data visualization", "etl", "nlp", "experimentation",
                   "forecasting", "excel"],
        "work": [
            "build predictive models and measure them against held out data",
            "design experiments and read results with statistical rigor",
            "turn raw event data into decisions executives can defend",
            "partner with product teams on measurement and instrumentation",
            "audit data quality and document every assumption in writing",
            "present findings with evidence trails back to source tables",
        ],
    },
    "operations": {
        "titles": ["Operations Manager", "District Manager", "Store Manager",
                   "General Manager", "Regional Operations Manager",
                   "Assistant General Manager"],
        "base_salary": 92000,
        "skills": ["operations management", "inventory management",
                   "p&l management", "team leadership", "customer experience",
                   "sales", "compliance", "excel", "communication"],
        "work": [
            "run multi-unit operations with full profit responsibility",
            "drive inventory accuracy and reduce shrink across locations",
            "hire train and coach teams through peak trading periods",
            "read weekly sales reports and act on variance the same day",
            "protect margin through labor planning and loss prevention",
            "raise customer experience while holding cost discipline",
        ],
    },
    "engineering": {
        "titles": ["Software Engineer", "Senior Software Engineer",
                   "Backend Engineer", "Platform Engineer",
                   "Full Stack Developer", "DevOps Engineer"],
        "base_salary": 132000,
        "skills": ["python", "javascript", "cloud", "apis", "sql",
                   "deep learning", "project management"],
        "work": [
            "ship reliable services with tests reviews and observability",
            "design interfaces other teams can build on without meetings",
            "debug production incidents and write the postmortem honestly",
            "improve deployment pipelines and rollback safety",
            "balance delivery speed against long term maintainability",
        ],
    },
    "people": {
        "titles": ["Recruiter", "Talent Acquisition Partner", "HR Manager",
                   "People Operations Specialist", "Career Coach"],
        "base_salary": 78000,
        "skills": ["recruiting", "communication", "team leadership",
                   "customer experience", "excel", "project management"],
        "work": [
            "screen candidates against evidence not keyword theatre",
            "keep every applicant informed of where they stand",
            "partner with hiring managers on structured interviews",
            "measure funnel conversion and fix the leakiest stage first",
            "protect candidate trust with honest timelines",
        ],
    },
    "product": {
        "titles": ["Product Manager", "Senior Product Manager",
                   "Program Manager", "Product Analyst", "Growth Manager"],
        "base_salary": 124000,
        "skills": ["project management", "statistics", "data visualization",
                   "communication", "experimentation", "sql", "forecasting"],
        "work": [
            "own a roadmap grounded in user evidence and revenue math",
            "define success metrics before building anything",
            "run discovery interviews and synthesize what people actually do",
            "coordinate engineering design and go to market launches",
            "kill features that do not move the metric they promised",
        ],
    },
}

# skill -> phrase as it appears in description text (alias from taxonomy)
SKILL_PHRASE = {
    "python": "python", "sql": "sql", "machine learning": "machine learning",
    "statistics": "statistical analysis", "data visualization": "dashboards",
    "etl": "data pipelines", "nlp": "natural language processing",
    "experimentation": "experiment design", "forecasting": "forecasting",
    "excel": "excel", "operations management": "store operations",
    "inventory management": "inventory control", "p&l management": "p&l",
    "team leadership": "hiring and training",
    "customer experience": "customer experience", "sales": "revenue growth",
    "compliance": "loss prevention", "javascript": "javascript",
    "cloud": "aws", "apis": "rest apis", "deep learning": "neural networks",
    "project management": "project management", "recruiting": "recruiting",
    "communication": "stakeholder communication",
}

_CO_A = ["Northwind","Harborlight","Cedarpoint","Brightpath","Summit","Lakeside",
         "Ironbridge","Willow Creek","Beacon","Marigold","Cobalt","Juniper",
         "Copperline","Fernwood","Granite","Solstice","Bluefin","Oakmont",
         "Pinnacle","Riverbend","Alder","Briarwood","Cinder","Dune","Ember",
         "Foxglove","Garnet","Holloway","Indigo","Kestrel"]
_CO_B = ["Retail","Health","Logistics","Education","Grocers","Financial",
         "Manufacturing","Hospitality","Software","Consumer Goods","Freight",
         "Insurance","Energy","Pharmacies","Home Stores","Media","Shipping",
         "Restaurants","Staffing","Utilities"]
COMPANIES = [f"{a} {b}" for a in _CO_A for b in _CO_B[::7]][:64]
INITIATIVES = [
    "you will rebuild the Monday reporting pack from scratch",
    "the first ninety days include listening tours at every site",
    "expect to present a turnaround plan to regional leadership",
    "you will shadow the outgoing lead for two full weeks",
    "a flagship remodel finishes in June and needs an owner",
    "the team just adopted a new scheduling platform in January",
    "you will run the annual inventory count across the district",
    "quarterly business reviews rotate between three hub cities",
    "the role owns the vendor scorecard for delivery partners",
    "you will mentor two deputies preparing for promotion",
    "a new loyalty program launches to members this autumn",
    "the department is consolidating two warehouses into one",
    "you will lead the response when weather closes locations",
    "the budget cycle starts in October with zero based planning",
    "you will audit cash handling at a sample of sites monthly",
    "the team hosts a community hiring fair every spring",
    "you will negotiate renewals with three major suppliers",
    "a pilot of self checkout kiosks begins at four locations",
    "you will publish a weekly note on wins misses and lessons",
    "the role coordinates with facilities on safety walkthroughs",
    "you will redesign the new hire training week end to end",
    "the district is testing extended evening hours this summer",
    "you will own the relationship with the local chamber of commerce",
    "a data cleanup project will retire three legacy trackers",
]
FOCUS = [
    "this quarter the priority is fixing the onboarding backlog",
    "the immediate mandate is a turnaround of underperforming units",
    "a new regional hub opens this spring and needs a founding lead",
    "the team is migrating reporting to a single weekly cadence",
    "leadership wants fewer meetings and clearer written decisions",
    "the role backfills a promotion and inherits a stable team",
    "growth into two new markets is the headline goal this year",
    "the focus is quality audits after a difficult audit season",
    "seasonal peak planning starts earlier than usual this year",
    "the department is piloting a four day scheduling model",
    "a vendor transition mid year will test planning discipline",
    "the mandate is rebuilding trust with frontline staff",
    "new leadership wants transparent numbers every Monday morning",
    "the team supports a flagship location with high visibility",
    "expansion hiring means interviews every week through autumn",
    "the priority is documenting tribal knowledge before retirements",
]
LOCATIONS = ["Vineland, NJ", "Philadelphia, PA", "New York, NY", "Boston, MA",
             "Chicago, IL", "Austin, TX", "Seattle, WA", "Denver, CO",
             "Columbus, OH", "Charlotte, NC", "Remote - US", "San Francisco, CA"]
HIGH_COST = {"New York, NY", "San Francisco, CA", "Seattle, WA", "Boston, MA", "Remote - US"}
SENIORITIES = ["entry", "junior", "mid", "senior", "lead", "executive"]
SENIORITY_PAY = {"entry": -26000, "junior": -14000, "mid": 0, "senior": 22000,
                 "lead": 38000, "executive": 65000}
SOURCES = ["fictional-board", "fictional-board", "partner-feed", "company-site"]
OPENINGS = [
    "{company} is hiring a {title} to join our {location} team.",
    "At {company}, the {title} owns outcomes, not activity.",
    "{company} seeks a {title} who can show proof of past impact.",
]
CLOSINGS = [
    "We reply to every applicant with a status update within ten business days.",
    "Bring evidence of work you have done; we verify claims respectfully.",
    "Benefits include health coverage, paid leave, and a learning budget.",
    "We publish salary bands and interview steps before the first call.",
]
FAKE_TITLES = ["Data Entry Clerk", "Remote Assistant", "Package Handler",
               "Customer Support Agent", "Virtual Office Helper"]
FAKE_BODIES = [
    "URGENT hiring today! No experience needed. Earn from home with weekly pay in cash. "
    "Contact us on telegram immediately, limited slots, act now!!! "
    "You will handle various tasks and general duties. Send bank account details to start.",
    "Act now, start tomorrow! Processing fee required for your starter kit fee. "
    "We pay by crypto payment or gift cards. Whatsapp only, apply today only!!! "
    "Flexible work from anywhere, other duties as assigned by manager via chat.",
    "URGENT! Earn from home reshipping packages. No experience needed, hiring today. "
    "Pay for training materials by wire transfer and send money to confirm your slot!!! "
    "Various tasks, general duties, flexible work from anywhere.",
]

def _slug(company: str) -> str:
    return re.sub(r"[^a-z0-9]", "", company.lower())

def _posted_day(rng: random.Random, days: int = 180) -> int:
    """Trend + weekly seasonality, so forecasting has real structure."""
    weights = []
    for d in range(days):
        trend = 1.0 + 0.9*(d/days)
        weekly = 1.35 if d % 7 in (1, 2, 3) else (0.55 if d % 7 in (5, 6) else 1.0)
        weights.append(trend*weekly)
    return rng.choices(range(days), weights=weights)[0]

def generate_jobs(n: int = 1200, seed: int = 42,
                  fake_share: float = 0.08, duplicate_share: float = 0.12) -> list[JobPosting]:
    rng = random.Random(seed)
    jobs: list[JobPosting] = []
    n_fake = int(n*fake_share)
    n_dup = int(n*duplicate_share)
    n_real = n - n_fake - n_dup
    categories = sorted(CATEGORIES)
    for i in range(n_real):
        category = categories[i % len(categories)] if i < len(categories)*40 else rng.choice(categories)
        spec = CATEGORIES[category]
        title = rng.choice(spec["titles"])
        seniority = rng.choices(SENIORITIES, weights=[1,2,4,3,1.5,0.5])[0]
        if "Senior" in title and seniority in ("entry","junior"):
            seniority = "senior"
        company = rng.choice(COMPANIES)
        location = rng.choice(LOCATIONS)
        remote = location.startswith("Remote") or rng.random() < 0.18
        if remote and rng.random() < 0.6:
            location = "Remote - US"
        skills = rng.sample(spec["skills"], k=rng.randint(3, 6))
        work = rng.sample(spec["work"], k=3)
        skill_phrases = ", ".join(SKILL_PHRASE[s] for s in skills)
        years = {"entry":1,"junior":2,"mid":4,"senior":7,"lead":9,"executive":12}[seniority]
        description = " ".join([
            rng.choice(OPENINGS).format(company=company, title=title, location=location),
            f"You will {work[0]}, {work[1]}, and {work[2]}.",
            f"Required strengths include {skill_phrases}.",
            f"We look for {years}+ years of relevant experience and clear stakeholder communication."
            if "communication" in skills else
            f"We look for {years}+ years of relevant experience and a record of measurable results.",
            " ".join(rng.sample(INITIATIVES, k=2)).capitalize() + ".",
            f"Context: {rng.choice(FOCUS)}; the team is {rng.randint(3,48)} people "
            f"supporting {rng.randint(1,60)} locations on a "
            f"${rng.randint(2,90)}M annual budget.",
            rng.choice(CLOSINGS),
        ])
        salary = (spec["base_salary"] + SENIORITY_PAY[seniority]
                  + (9000 if location in HIGH_COST else 0)
                  + (4000 if remote else 0)
                  + 1800*len(skills)
                  + rng.gauss(0, 6500))
        salary = max(32000.0, round(salary/500)*500)
        jobs.append(JobPosting(
            job_id=f"job-{i:05d}", title=title, company=company, location=location,
            description=description, source=rng.choice(SOURCES),
            posted_day=_posted_day(rng),
            salary_min=round(salary*0.92), salary_max=round(salary*1.08),
            remote=remote, seniority=seniority, category=category,
            skills_labeled=sorted(skills),
            contact_email=f"careers@{_slug(company)}.example.com",
            apply_url=f"https://fictional-board.example.com/jobs/{i}",
        ))
    # duplicates: same opening, new board, cosmetic mutations
    originals = rng.sample(jobs, k=min(n_dup, len(jobs)))
    for k, orig in enumerate(originals):
        title = orig.title.replace("Senior", "Sr.").replace("Manager", "Mgr")
        if title == orig.title:
            title = orig.title + " (Hybrid)" if not orig.remote else orig.title + " - Remote"
        sentences = orig.description.split(". ")
        mutated = ". ".join(sentences[1:] + sentences[:1])  # rotate opening
        jobs.append(JobPosting(
            job_id=f"dup-{k:05d}", title=title,
            company=orig.company + rng.choice([" Inc.", " LLC", ", Inc."]),
            location=orig.location, description=mutated,
            source=rng.choice(["partner-feed", "aggregator-x", "fictional-board"]),
            posted_day=min(179, orig.posted_day + rng.randint(1, 9)),
            salary_min=orig.salary_min, salary_max=orig.salary_max,
            remote=orig.remote, seniority=orig.seniority, category=orig.category,
            duplicate_of=orig.job_id, skills_labeled=list(orig.skills_labeled),
            contact_email=orig.contact_email,
            apply_url=f"https://aggregator-x.example.com/posting/{k}",
        ))
    # fake postings
    for k in range(n_fake):
        title = rng.choice(FAKE_TITLES)
        jobs.append(JobPosting(
            job_id=f"fake-{k:05d}", title=title,
            company=rng.choice(["QuickHire Solutions", "Global Remote Jobs",
                                "FastCash Careers", "Premier Workforce LLC"]),
            location="Remote - US",
            description=rng.choice(FAKE_BODIES),
            source=rng.choice(["partner-feed", "aggregator-x"]),
            posted_day=_posted_day(rng),
            salary_min=185000.0, salary_max=240000.0,
            remote=True, seniority="entry", category="people",
            is_fake=True, skills_labeled=[],
            contact_email=f"hiring.quick{k}@gmail.com",
            apply_url=f"https://quick-apply-now.example.net/{k}",
        ))
    rng.shuffle(jobs)
    return jobs

def demand_series(jobs: list[JobPosting], days: int = 180,
                  category: str | None = None) -> list[float]:
    counts = [0.0]*days
    for job in jobs:
        if job.is_fake or job.duplicate_of:
            continue  # verified demand only: fakes and dupes excluded
        if category and job.category != category:
            continue
        if 0 <= job.posted_day < days:
            counts[job.posted_day] += 1
    return counts

def salary_by_category(jobs) -> dict:
    from collections import defaultdict
    groups = defaultdict(list)
    for job in jobs:
        if job.salary_mid and not job.is_fake:
            groups[job.category].append(job.salary_mid)
    out = {}
    for cat in sorted(groups):
        vals = sorted(groups[cat])
        out[cat] = {"n": len(vals), "median_usd": round(vals[len(vals)//2]),
                    "mean_usd": round(sum(vals)/len(vals)),
                    "p25_usd": round(vals[len(vals)//4]),
                    "p75_usd": round(vals[3*len(vals)//4])}
    return out
