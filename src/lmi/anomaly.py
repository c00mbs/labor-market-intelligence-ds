"""Fake / scam job-posting detection.

Two independent layers, because either alone is gameable:
1. Auditable red-flag features (free-mail contact, wire-transfer language,
   salary far above market for the seniority, urgency pressure, no company
   footprint in the text, off-platform apply links).
2. A logistic-regression classifier trained on those features plus text
   statistics, so combinations of weak signals still surface.

Output is a probability plus the named flags that fired -- a moderator (or a
candidate) sees *why*, never just a verdict.
"""
from __future__ import annotations
import math, re
from collections import Counter
from .logistic import LogisticRegression
from .metrics import classification_report, roc_auc, log_loss
from .text import tokenize

FREE_MAIL = ("gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "protonmail.com")
SCAM_PHRASES = [
    "wire transfer", "gift cards", "send money", "processing fee",
    "no experience needed", "earn from home", "weekly pay in cash",
    "telegram", "whatsapp only", "crypto payment", "bank account details",
    "pay for training", "starter kit fee", "money mule", "reshipping",
]
URGENCY = ["urgent", "immediately", "act now", "limited slots", "apply today only",
           "hiring today", "start tomorrow"]
VAGUE = ["various tasks", "general duties", "other duties as assigned by manager via chat",
         "flexible work from anywhere"]

def red_flag_features(job) -> dict[str, float]:
    text = job.description.lower()
    tokens = tokenize(job.description, remove_stopwords=False)
    caps = sum(1 for c in job.description if c.isupper())
    letters = sum(1 for c in job.description if c.isalpha()) or 1
    email_domain = job.contact_email.split("@")[-1].lower() if "@" in job.contact_email else ""
    salary = job.salary_mid or 0
    return {
        "free_mail_contact": 1.0 if email_domain in FREE_MAIL else 0.0,
        "missing_contact": 1.0 if not job.contact_email else 0.0,
        "scam_phrase_count": float(sum(text.count(p) for p in SCAM_PHRASES)),
        "urgency_count": float(sum(text.count(p) for p in URGENCY)),
        "vague_duty_count": float(sum(text.count(p) for p in VAGUE)),
        "caps_ratio": caps/letters,
        "exclamation_count": float(job.description.count("!")),
        "desc_words": float(len(tokens)),
        "salary_over_200k": 1.0 if salary > 200_000 else 0.0,
        "salary_missing": 1.0 if not salary else 0.0,
        "company_mentioned": 1.0 if job.company.split()[0].lower() in text else 0.0,
        "off_platform_apply": 1.0 if job.apply_url and "fictional-board" not in job.apply_url
                              and job.company.split()[0].lower() not in job.apply_url.lower() else 0.0,
        "remote": 1.0 if job.remote else 0.0,
        "unique_token_ratio": len(set(tokens))/max(len(tokens),1),
    }

def fired_flags(job) -> list[str]:
    feats = red_flag_features(job)
    flags = []
    if feats["free_mail_contact"]: flags.append("contact is a free-mail address, not a company domain")
    if feats["missing_contact"]: flags.append("no contact email provided")
    if feats["scam_phrase_count"]: flags.append(f"{int(feats['scam_phrase_count'])} known scam phrase(s) present")
    if feats["urgency_count"] >= 2: flags.append("repeated urgency pressure")
    if feats["caps_ratio"] > 0.12: flags.append("excessive capitalization")
    if feats["exclamation_count"] >= 3: flags.append("excessive exclamation marks")
    if feats["salary_over_200k"] and job.seniority in ("entry","junior"):
        flags.append("salary implausibly high for stated seniority")
    if not feats["company_mentioned"]: flags.append("company never named in description")
    if feats["off_platform_apply"]: flags.append("apply link leaves the platform to an unrelated domain")
    if feats["desc_words"] < 45: flags.append("description too thin to verify the role")
    return flags

class FakeJobDetector:
    def __init__(self):
        self.model = LogisticRegression(lr=0.4, epochs=400, l2=0.02)

    def fit(self, jobs) -> "FakeJobDetector":
        X = [red_flag_features(j) for j in jobs]
        y = [1 if j.is_fake else 0 for j in jobs]
        self.model.fit(X, y)
        return self

    def predict_one(self, job) -> dict:
        prob = self.model.predict_proba_one(red_flag_features(job))
        return {"job_id": job.job_id, "fake_probability": round(prob,4),
                "verdict": "likely_fake" if prob >= 0.5 else "likely_real",
                "flags": fired_flags(job)}

    def evaluate(self, jobs) -> dict:
        y = [1 if j.is_fake else 0 for j in jobs]
        probs = [self.model.predict_proba_one(red_flag_features(j)) for j in jobs]
        pred = [1 if p >= 0.5 else 0 for p in probs]
        report = classification_report(y, pred)
        return {"accuracy": round(report["accuracy"],4),
                "fake_precision": round(report["per_class"].get("1",{}).get("precision",0),4),
                "fake_recall": round(report["per_class"].get("1",{}).get("recall",0),4),
                "fake_f1": round(report["per_class"].get("1",{}).get("f1",0),4),
                "roc_auc": round(roc_auc(y, probs),4),
                "log_loss": round(log_loss(y, probs),4),
                "n": len(y), "n_fake_labeled": sum(y),
                "coefficients": self.model.coefficients()}

def isolation_style_outliers(jobs, top_k: int = 10) -> list[dict]:
    """Unsupervised companion: z-distance on red-flag features, no labels."""
    feats = [red_flag_features(j) for j in jobs]
    names = sorted(feats[0]) if feats else []
    stats = {}
    for name in names:
        vals = [f[name] for f in feats]
        mean = sum(vals)/len(vals)
        var = sum((v-mean)**2 for v in vals)/len(vals)
        stats[name] = (mean, math.sqrt(var) or 1.0)
    ranked = []
    for job, f in zip(jobs, feats):
        dist = math.sqrt(sum(((f[n]-stats[n][0])/stats[n][1])**2 for n in names))
        ranked.append({"job_id": job.job_id, "outlier_distance": round(dist,3),
                       "is_fake_labeled": job.is_fake, "flags": fired_flags(job)})
    ranked.sort(key=lambda r: (-r["outlier_distance"], r["job_id"]))
    return ranked[:top_k]
