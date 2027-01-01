"""Aggregates for the charts. Only non-sensitive columns are ever read from disk."""
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_GROUP = 10  # groups smaller than this are not shown

DIMENSIONS = {
    "DepartmentName": "Department", "FunctionGroup": "Function group", "JobLevel": "Job level",
    "JobTitle": "Job title", "TenureGroup": "Tenure group", "WorkerType": "Worker type",
    "EmploymentType": "Employment type", "RemoteStatus": "Work arrangement",
    "Region": "Region", "LocationName": "Location", "FTE": "FTE",
}
FILTERS = ["DepartmentName", "WorkerType", "RemoteStatus", "Region"]
ORDERED = {"JobLevel": None, "FTE": None, "TenureGroup": ["<1 yr", "1-3 yrs", "3-5 yrs", "5-10 yrs", "10+ yrs"]}
LINKED = ["DepartmentName", "FunctionGroup", "JobLevel", "Exempt", "State", "Region"]


@lru_cache(maxsize=1)
def workforce() -> pd.DataFrame:
    columns = list(DIMENSIONS) + ["Exempt", "State", "AttritionFlag"]
    return pd.read_csv(DATA / "Employee_Attrition_Analysis_Ready.csv", usecols=columns)


def filtered(filters: dict) -> pd.DataFrame:
    frame = workforce()
    for column, value in filters.items():
        if column in FILTERS and value:
            frame = frame[frame[column].astype(str) == value]
    return frame


def totals(frame: pd.DataFrame) -> dict:
    total = len(frame)
    left = int(frame["AttritionFlag"].sum())
    active = total - left
    if total < MIN_GROUP:
        return {"total": None, "active": None, "terminated": None, "share": None,
                "suppressed": True, "outcome_suppressed": True}
    if left < MIN_GROUP or active < MIN_GROUP:
        # Suppress both outcome counts together so neither can be derived from total.
        return {"total": total, "active": None, "terminated": None, "share": None,
                "suppressed": False, "outcome_suppressed": True}
    return {"total": total, "active": active, "terminated": left,
            "share": left / total, "suppressed": False, "outcome_suppressed": False}


def breakdown(frame: pd.DataFrame, column: str) -> dict:
    grouped = frame.groupby(column)["AttritionFlag"].agg(["size", "sum"])
    if column in ORDERED:
        order = ORDERED[column]
        grouped = grouped.reindex([k for k in order if k in grouped.index]) if order else grouped.sort_index()
    else:
        grouped = grouped.sort_values("size", ascending=False)

    total_records = int(grouped["size"].sum())
    total_terminated = int(grouped["sum"].sum())
    total_active = total_records - total_terminated

    visible_keys = [k for k, r in grouped.iterrows() if int(r["size"]) >= MIN_GROUP]
    hidden_keys = [k for k, r in grouped.iterrows() if int(r["size"]) < MIN_GROUP]

    # Secondary count suppression: if exactly 1 group is hidden for count < MIN_GROUP,
    # hide the smallest remaining visible group so its count cannot be recovered by subtraction.
    if len(hidden_keys) == 1 and visible_keys:
        smallest_key = min(visible_keys, key=lambda k: int(grouped.loc[k, "size"]))
        visible_keys.remove(smallest_key)
        hidden_keys.append(smallest_key)

    rows = []
    for key in visible_keys:
        r = grouped.loc[key]
        count = int(r["size"])
        terminated = int(r["sum"])
        active = count - terminated
        outcome_suppressed = (terminated < MIN_GROUP or active < MIN_GROUP)
        rows.append({
            "label": str(key),
            "count": count,
            "terminated": None if outcome_suppressed else terminated,
            "active": None if outcome_suppressed else active,
            "share": None if outcome_suppressed else float(terminated / count),
            "outcome_suppressed": outcome_suppressed,
        })

    # Secondary outcome suppression: ensure hidden/suppressed outcome counts cannot be
    # recovered by subtracting visible unsuppressed rows from the aggregate KPI totals.
    while True:
        unsuppressed = [r for r in rows if not r["outcome_suppressed"]]
        suppressed_visible = len(rows) - len(unsuppressed)
        unshown_terminated = total_terminated - sum(r["terminated"] for r in unsuppressed)
        unshown_active = total_active - sum(r["active"] for r in unsuppressed)
        total_unshown_groups = len(hidden_keys) + suppressed_visible
        # Treat zero residuals the same as 1..MIN_GROUP-1 whenever suppressed groups remain,
        # so subtracting visible rows from aggregate totals cannot reveal suppressed zeros.
        needs_secondary = total_unshown_groups > 0 and (
            total_unshown_groups == 1
            or unshown_terminated < MIN_GROUP
            or unshown_active < MIN_GROUP
        )
        if not needs_secondary or not unsuppressed:
            break
        target = min(unsuppressed, key=lambda r: (min(r["terminated"], r["active"]), r["count"]))
        target["terminated"] = None
        target["active"] = None
        target["share"] = None
        target["outcome_suppressed"] = True

    outcome_hidden = sum(1 for r in rows if r["outcome_suppressed"])
    visible_shares = [r["share"] for r in rows if r["share"] is not None]
    return {
        "column": column,
        "title": DIMENSIONS[column],
        "rows": rows,
        "hidden": len(hidden_keys),
        "outcome_hidden": outcome_hidden,
        "max_count": max((r["count"] for r in rows), default=1),
        "max_share": max(visible_shares, default=0) or 1,
    }


def pie(title: str, items: list, keep: int = 5, suppressed: bool = False) -> dict:
    """Pie slices for (label, count) pairs; anything past `keep` is grouped as Other."""
    if suppressed:
        return {"title": title, "slices": [], "total": None, "suppressed": True}
    items = [(label, int(count)) for label, count in items if count is not None and count > 0]
    if len(items) > keep + 1:
        items = sorted(items, key=lambda item: -item[1])
        items = items[:keep] + [("Other", sum(count for _, count in items[keep:]))]
    total = sum(count for _, count in items)
    slices, angle = [], -math.pi / 2
    for index, (label, count) in enumerate(items):
        share = count / total
        end = angle + share * 2 * math.pi
        path = (f"M50 50 L{50 + 48 * math.cos(angle):.3f} {50 + 48 * math.sin(angle):.3f} "
                f"A48 48 0 {int(share > 0.5)} 1 {50 + 48 * math.cos(end):.3f} {50 + 48 * math.sin(end):.3f}Z")
        slices.append({"label": label, "count": count, "share": share, "path": path,
                       "slot": "other" if label == "Other" else index + 1})
        angle = end
    return {"title": title, "slices": slices, "total": total, "suppressed": False}


def status_pie(frame: pd.DataFrame) -> dict:
    t = totals(frame)
    if t["suppressed"] or t["outcome_suppressed"]:
        return pie("Active and terminated", [], suppressed=True)
    return pie("Active and terminated", [("Active", t["active"]), ("Terminated", t["terminated"])])


def composition_pie(frame: pd.DataFrame, column: str, title: str = "") -> dict:
    """Records per group. Groups under MIN_GROUP (and secondary-suppressed groups) are omitted."""
    data = breakdown(frame, column)
    rows = data["rows"]
    return pie(title or "Records by " + DIMENSIONS[column].lower(), [(r["label"], r["count"]) for r in rows],
               suppressed=(not rows and data["hidden"] > 0))


def terminations_pie(frame: pd.DataFrame, column: str) -> dict:
    """Where the terminated records sit, omitting groups with suppressed outcome counts (< MIN_GROUP)."""
    data = breakdown(frame, column)
    rows = [r for r in data["rows"] if not r["outcome_suppressed"] and r["terminated"] is not None]
    if not rows:
        return pie("Terminated records by " + DIMENSIONS[column].lower(), [],
                   suppressed=(data["hidden"] > 0 or data["outcome_hidden"] > 0))
    return pie("Terminated records by " + DIMENSIONS[column].lower(),
               [(r["label"], r["terminated"]) for r in sorted(rows, key=lambda r: -r["terminated"])])


def filter_options() -> dict:
    return {c: sorted(workforce()[c].dropna().astype(str).unique()) for c in FILTERS}


@lru_cache(maxsize=1)
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(DATA / "Employee_Attrition_Predictions.csv",
                       usecols=["PredictedAttritionProbability", "PredictedClass",
                                "ClassificationThreshold", "ActualAttritionFlag"])


def score_histogram(bins: int = 24) -> dict:
    frame = test_predictions()
    scores = frame["PredictedAttritionProbability"]
    threshold = float(frame["ClassificationThreshold"].iloc[0])
    low, high = 0.03, 0.16
    width = (high - low) / bins
    index = ((scores - low) // width).clip(0, bins - 1).astype(int)
    counts = index.value_counts().reindex(range(bins), fill_value=0)
    rows = [{"from": low + i * width, "to": low + (i + 1) * width, "count": int(counts[i])} for i in range(bins)]
    return {"rows": rows, "max": max(r["count"] for r in rows), "total": len(frame),
            "flagged": int(frame["PredictedClass"].sum()), "threshold": threshold,
            "threshold_pct": (threshold - low) / (high - low) * 100, "low": low, "high": high}


def confusion() -> dict:
    f = test_predictions()
    p, a = f["PredictedClass"], f["ActualAttritionFlag"]
    tp, fp = int(((p == 1) & (a == 1)).sum()), int(((p == 1) & (a == 0)).sum())
    fn, tn = int(((p == 0) & (a == 1)).sum()), int(((p == 0) & (a == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(f),
            "precision": tp / (tp + fp), "recall": tp / (tp + fn), "accuracy": (tp + tn) / len(f)}


@lru_cache(maxsize=1)
def input_links() -> dict:
    """Which fields a job title and a location fix in the dataset."""
    frame = workforce()
    jobs = frame.drop_duplicates("JobTitle").set_index("JobTitle")
    places = frame.drop_duplicates("LocationName").set_index("LocationName")
    return {
        "JobTitle": {str(k): {"DepartmentName": str(r.DepartmentName), "FunctionGroup": str(r.FunctionGroup),
                              "JobLevel": int(r.JobLevel), "Exempt": bool(r.Exempt)} for k, r in jobs.iterrows()},
        "LocationName": {str(k): {"State": str(r.State), "Region": str(r.Region)} for k, r in places.iterrows()},
    }
