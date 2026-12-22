"""Slice-based fairness / robustness evaluation.

We do not infer protected attributes about people -- ever. What we can and
must check is whether the *system* behaves evenly across the slices it will
actually meet: remote vs on-site, region, seniority band, posting source.
A model that is accurate on average but collapses on one slice will quietly
bury real candidates from that slice.
"""
from __future__ import annotations
from collections import defaultdict
from .metrics import accuracy, mae

def slice_classification(jobs, y_true, y_pred, slice_fn, min_n=8) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, job in enumerate(jobs):
        groups[str(slice_fn(job))].append(i)
    slices = {}
    for name in sorted(groups):
        idx = groups[name]
        if len(idx) < min_n:
            slices[name] = {"n": len(idx), "note": "below minimum slice size"}
            continue
        slices[name] = {
            "n": len(idx),
            "accuracy": round(accuracy([y_true[i] for i in idx],
                                       [y_pred[i] for i in idx]), 4),
            "positive_rate_true": round(sum(y_true[i] for i in idx)/len(idx),4)
                if all(isinstance(y_true[i], int) for i in idx) else None,
            "positive_rate_pred": round(sum(y_pred[i] for i in idx)/len(idx),4)
                if all(isinstance(y_pred[i], int) for i in idx) else None,
        }
    measured = [v["accuracy"] for v in slices.values() if "accuracy" in v]
    return {"slices": slices,
            "accuracy_gap_max_min": round(max(measured)-min(measured),4) if len(measured)>1 else 0.0,
            "worst_slice_accuracy": round(min(measured),4) if measured else None}

def slice_regression(jobs, y_true, y_pred, slice_fn, min_n=8) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, job in enumerate(jobs):
        groups[str(slice_fn(job))].append(i)
    slices = {}
    for name in sorted(groups):
        idx = groups[name]
        if len(idx) < min_n:
            slices[name] = {"n": len(idx), "note": "below minimum slice size"}
            continue
        errors = [y_pred[i]-y_true[i] for i in idx]  # signed: bias direction matters
        slices[name] = {"n": len(idx),
                        "mae_usd": round(mae([y_true[i] for i in idx],
                                             [y_pred[i] for i in idx])),
                        "mean_signed_error_usd": round(sum(errors)/len(errors))}
    maes = [v["mae_usd"] for v in slices.values() if "mae_usd" in v]
    return {"slices": slices,
            "mae_gap_max_min_usd": (max(maes)-min(maes)) if len(maes)>1 else 0}

def region_of(job) -> str:
    loc = job.location.lower()
    if job.remote or "remote" in loc:
        return "remote"
    if any(c in loc for c in ("new york","boston","philadelphia","vineland","new jersey")):
        return "northeast"
    if any(c in loc for c in ("san francisco","seattle","los angeles","austin","denver")):
        return "west"
    if any(c in loc for c in ("chicago","columbus","detroit")):
        return "midwest"
    return "south/other"

def fairness_report(category_jobs, y_true_cat, y_pred_cat,
                    fake_jobs, y_true_fake, y_pred_fake,
                    salary_jobs, y_true_sal, y_pred_sal) -> dict:
    return {
        "note": ("Slices are operational (remote/region/seniority/source). "
                 "No protected attributes are inferred or used."),
        "category_by_remote": slice_classification(
            category_jobs, y_true_cat, y_pred_cat,
            lambda j: "remote" if j.remote else "on-site"),
        "category_by_region": slice_classification(
            category_jobs, y_true_cat, y_pred_cat, region_of),
        "fake_detection_by_source": slice_classification(
            fake_jobs, y_true_fake, y_pred_fake, lambda j: j.source),
        "fake_detection_by_seniority": slice_classification(
            fake_jobs, y_true_fake, y_pred_fake, lambda j: j.seniority),
        "salary_by_region": slice_regression(
            salary_jobs, y_true_sal, y_pred_sal, region_of),
        "salary_by_seniority": slice_regression(
            salary_jobs, y_true_sal, y_pred_sal, lambda j: j.seniority),
    }
