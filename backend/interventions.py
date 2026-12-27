"""Voluntary retention intervention library and in-process review tracking."""
from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime, timezone

from .config import PROJECT_ROOT, RECORD_SCOPE
from .schemas import failure, success

_LIBRARY_PATH = PROJECT_ROOT / "data" / "retention_interventions" / "Intervention_Library.json"
_PLANS: dict[str, dict] = {}
STATUSES = {"Proposed", "Pending Approval", "Approved", "In Progress", "Completed", "Declined", "Cancelled"}
TRANSITIONS = {"Proposed": {"Pending Approval", "Declined", "Cancelled"},
               "Pending Approval": {"Approved", "Declined", "Cancelled"},
               "Approved": {"In Progress", "Cancelled"},
               "In Progress": {"Completed", "Cancelled"},
               "Completed": set(), "Declined": set(), "Cancelled": set()}
_CATEGORY_ALIASES = {
    "career progression": "Career Development", "career growth": "Career Development",
    "learning": "Learning and Skill Development", "skill development": "Learning and Skill Development",
    "training": "Learning and Skill Development", "role clarity": "Role Clarity and Responsibility Alignment",
    "responsibility alignment": "Role Clarity and Responsibility Alignment",
    "workload": "Workload and Work-Life Balance", "work life balance": "Workload and Work-Life Balance",
    "manager communication": "Manager-Employee Communication", "communication": "Manager-Employee Communication",
    "recognition": "Recognition and Employee Engagement", "employee engagement": "Recognition and Employee Engagement",
    "compensation": "Compensation and Benefits Review", "benefits": "Compensation and Benefits Review",
    "flexibility": "Workplace Flexibility and Support", "workplace support": "Workplace Flexibility and Support",
}


def _library() -> list[dict]:
    try:
        payload = json.loads(_LIBRARY_PATH.read_text(encoding="utf-8"))
        return payload["library"]
    except Exception:
        return []


def create_retention_plan(recommendation: dict) -> dict:
    """Map explicit recommendation categories; all generated interventions start Proposed."""
    if isinstance(recommendation, dict) and "recommendation" in recommendation:
        recommendation = recommendation["recommendation"]
    if not isinstance(recommendation, dict) or recommendation.get("human_review_required") is not True:
        return failure("INVALID_INPUT", "A validated recommendation requiring human review is required.")
    record_id = recommendation.get("employee_record_id", "ANONYMOUS")
    if not isinstance(record_id, str) or not re.fullmatch(r"(?:TEST-\d{6}|ANONYMOUS(?:-[A-Z0-9_-]+)?)", record_id):
        return failure("INVALID_INPUT", "Only an anonymous TEST record ID or ANONYMOUS label is accepted.")
    interventions = recommendation.get("recommended_interventions")
    if not isinstance(interventions, list):
        return failure("INVALID_INPUT", "recommended_interventions must be a list.")
    library = _library()
    plans = {}
    unmatched = []
    for item in interventions:
        if not isinstance(item, dict) or not isinstance(item.get("category"), str):
            continue
        category = item["category"].casefold()
        match = next((entry for entry in library if entry["category"].casefold() == category), None)
        if match is None:
            canonical = next((target for alias, target in _CATEGORY_ALIASES.items() if alias in category), None)
            match = next((entry for entry in library if entry["category"] == canonical), None)
        if match is None:
            unmatched.append({"category": item["category"], "reason": "No explicit intervention library match; human review required."})
            continue
        intervention_id = match["intervention_id"]
        if intervention_id in plans:
            plans[intervention_id]["source_recommendations"].append(item)
            continue
        today = date.today().isoformat()
        plans[intervention_id] = {
            "intervention_id": intervention_id, "category": match["category"],
            "intervention_name": match["intervention_name"], "description": match["description"],
            "objective": match["objective"], "source_recommendations": [item],
            "success_indicators": match["success_indicators"],
            "suggested_follow_up_days": match["suggested_follow_up_days"],
            "date_proposed": today, "date_approved": None, "date_started": None,
            "date_completed": None, "follow_up_date": None, "status": "Proposed",
            "approved_by": None, "assigned_hr_owner": "", "outcome": None,
            "required_approval": match["required_approval"], "limitations": match["limitations"],
            "human_review_required": True,
        }
    plan_id = "PLAN-" + uuid.uuid4().hex[:12].upper()
    plan = {"plan_id": plan_id, "employee_record_id": record_id,
            "record_scope": RECORD_SCOPE, "model_assessment": recommendation.get("model_assessment"),
            "source_recommendation": recommendation, "proposed_interventions": list(plans.values()),
            "unmatched_recommendation_categories": unmatched,
            "approval_status": "Proposed", "human_review_required": True,
            "plan_created_at": datetime.now(timezone.utc).isoformat(),
            "storage_scope": "In-process memory only; not durable across process restart."}
    _PLANS[plan_id] = plan
    return success(plan)


def get_retention_plan(plan_id: str) -> dict:
    plan = _PLANS.get(plan_id)
    if plan is None:
        return failure("NOT_FOUND", "Retention plan was not found in this backend process.")
    return success(plan)


def get_retention_summary(plan_id: str) -> dict:
    """Return per-plan process counts and conservative descriptive rates."""
    plan = _PLANS.get(plan_id)
    if plan is None:
        return failure("NOT_FOUND", "Retention plan was not found in this backend process.")
    items = plan["proposed_interventions"]
    counts = {status: sum(item["status"] == status for item in items) for status in sorted(STATUSES)}
    decisions = [item for item in items if item["status"] in {"Approved", "In Progress", "Completed", "Declined"}]
    approved = [item for item in items if item["status"] in {"Approved", "In Progress", "Completed"}]
    summary = {"plan_id": plan_id, "intervention_count": len(items), "status_counts": counts,
               "outcome_records": sum(item["outcome"] is not None for item in items),
               "approval_rate": (sum(item["status"] in {"Approved", "In Progress", "Completed"} for item in decisions) / len(decisions)) if decisions else None,
               "completion_rate": (sum(item["status"] == "Completed" for item in approved) / len(approved)) if approved else None,
               "causal_effectiveness_claim": False,
               "interpretation": "Descriptive process summary only; it does not establish intervention effectiveness."}
    return success(summary)


def update_retention_plan(plan_id: str, intervention_id: str, status: str,
                          approved_by: str | None = None) -> dict:
    plan = _PLANS.get(plan_id)
    if plan is None:
        return failure("NOT_FOUND", "Retention plan was not found in this backend process.")
    item = next((x for x in plan["proposed_interventions"] if x["intervention_id"] == intervention_id), None)
    if item is None:
        return failure("NOT_FOUND", "Intervention was not found in the retention plan.")
    if status not in STATUSES or status not in TRANSITIONS[item["status"]]:
        return failure("INVALID_INPUT", f"Invalid status transition from {item['status']} to {status!r}.")
    if status == "Approved" and (not isinstance(approved_by, str) or not approved_by.strip()):
        return failure("INVALID_INPUT", "Approval requires an explicit human reviewer name or role.")
    item["status"] = status
    if status == "Approved":
        item["approved_by"] = approved_by.strip()
        item["date_approved"] = date.today().isoformat()
    elif status == "In Progress":
        item["date_started"] = date.today().isoformat()
    elif status == "Completed":
        item["date_completed"] = date.today().isoformat()
    states = [x["status"] for x in plan["proposed_interventions"]]
    if states and all(value == "Completed" for value in states):
        plan["approval_status"] = "Completed"
    elif any(value == "In Progress" for value in states):
        plan["approval_status"] = "In Progress"
    elif any(value == "Approved" for value in states):
        plan["approval_status"] = "Approved"
    elif any(value == "Pending Approval" for value in states):
        plan["approval_status"] = "Pending Approval"
    return success(item)


def record_retention_outcome(plan_id: str, intervention_id: str, outcome: dict) -> dict:
    plan = _PLANS.get(plan_id)
    if plan is None:
        return failure("NOT_FOUND", "Retention plan was not found in this backend process.")
    item = next((x for x in plan["proposed_interventions"] if x["intervention_id"] == intervention_id), None)
    if item is None:
        return failure("NOT_FOUND", "Intervention was not found in the retention plan.")
    allowed = {"employee_participation", "hr_observations", "outcome_notes", "employee_feedback",
               "employee_feedback_rating", "observed_changes", "follow_up_completed",
               "actual_attrition_outcome", "actual_outcome_source"}
    if not isinstance(outcome, dict) or not outcome or set(outcome) - allowed:
        return failure("INVALID_INPUT", "Outcome must contain only supported, explicitly observed fields.")
    if "retention_success" in outcome or "caused_retention" in outcome:
        return failure("INVALID_INPUT", "Causal success claims are not accepted.")
    participation = outcome.get("employee_participation")
    if participation is not None and participation not in {"Participated", "Declined", "Not recorded"}:
        return failure("INVALID_INPUT", "employee_participation must be Participated, Declined or Not recorded.")
    rating = outcome.get("employee_feedback_rating")
    if rating is not None and (type(rating) is not int or not 1 <= rating <= 5):
        return failure("INVALID_INPUT", "employee_feedback_rating must be an integer from 1 to 5.")
    if outcome.get("follow_up_completed") is not None and type(outcome["follow_up_completed"]) is not bool:
        return failure("INVALID_INPUT", "follow_up_completed must be Boolean or null.")
    if outcome.get("actual_attrition_outcome") not in (None, 0, 1) or isinstance(outcome.get("actual_attrition_outcome"), bool):
        return failure("INVALID_INPUT", "actual_attrition_outcome must be 0, 1 or null.")
    if outcome.get("actual_attrition_outcome") is not None and not outcome.get("actual_outcome_source"):
        return failure("INVALID_INPUT", "A separately verified attrition outcome requires a source.")
    for field in ("hr_observations", "outcome_notes", "employee_feedback", "actual_outcome_source"):
        if outcome.get(field) is not None and not isinstance(outcome[field], str):
            return failure("INVALID_INPUT", f"{field} must be text or null.")
    if outcome.get("observed_changes") is not None and (not isinstance(outcome["observed_changes"], list)
            or not all(isinstance(value, str) for value in outcome["observed_changes"])):
        return failure("INVALID_INPUT", "observed_changes must be a list of strings or null.")
    if item["status"] not in {"In Progress", "Completed"}:
        return failure("INVALID_INPUT", "Outcomes can be recorded only for In Progress or Completed interventions.")
    item["outcome"] = {**outcome, "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
    return success(item)
