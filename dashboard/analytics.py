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
    return {"total": total, "active": total - left, "terminated": left,
            "share": left / total if total >= MIN_GROUP else None}


def breakdown(frame: pd.DataFrame, column: str) -> dict:
    grouped = frame.groupby(column)["AttritionFlag"].agg(["size", "sum"])
    if column in ORDERED:
        order = ORDERED[column]
        grouped = grouped.reindex([k for k in order if k in grouped.index]) if order else grouped.sort_index()
    else:
        grouped = grouped.sort_values("size", ascending=False)
    rows = [{"label": str(key), "count": int(r["size"]), "terminated": int(r["sum"]),
             "active": int(r["size"] - r["sum"]), "share": float(r["sum"] / r["size"])}
            for key, r in grouped.iterrows() if r["size"] >= MIN_GROUP]
    return {"column": column, "title": DIMENSIONS[column], "rows": rows,
            "hidden": int((grouped["size"] < MIN_GROUP).sum()),
            "max_count": max((r["count"] for r in rows), default=1),
            "max_share": max((r["share"] for r in rows), default=0) or 1}


def pie(title: str, items: list, keep: int = 5) -> dict:
    """Pie slices for (label, count) pairs; anything past `keep` is grouped as Other."""
    items = [(label, int(count)) for label, count in items if count > 0]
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
    return {"title": title, "slices": slices, "total": total}


def status_pie(frame: pd.DataFrame) -> dict:
    t = totals(frame)
    return pie("Active and terminated", [("Active", t["active"]), ("Terminated", t["terminated"])])


def composition_pie(frame: pd.DataFrame, column: str, title: str = "") -> dict:
    """Records per group. Groups under MIN_GROUP are left out, as in the bar charts."""
    rows = breakdown(frame, column)["rows"]
    return pie(title or "Records by " + DIMENSIONS[column].lower(), [(r["label"], r["count"]) for r in rows])


def terminations_pie(frame: pd.DataFrame, column: str) -> dict:
    """Where the terminated records sit."""
    rows = breakdown(frame, column)["rows"]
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
