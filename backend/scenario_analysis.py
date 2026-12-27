"""What-if and one-feature sensitivity analysis over the existing model."""
from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from .config import CAUSAL_LIMITATION, RECORD_SCOPE, REJECTED_FIELDS
from .prediction import ArtifactError, InputValidationError, ModelBundle, load_model, predict_employee, validate_employee_data
from .schemas import failure, success

SCENARIO_NOTICE = "A hypothetical change in model inputs is not evidence that making that real-world change would cause attrition risk to decrease."


def run_scenario(employee_data: dict, changes: dict, bundle: ModelBundle | None = None) -> dict:
    try:
        model = bundle or load_model()
        baseline_row = validate_employee_data(employee_data, model)
        if not isinstance(changes, dict):
            raise InputValidationError("changes must be an object mapping permitted features to values.")
        forbidden = sorted(set(changes) & REJECTED_FIELDS)
        if forbidden:
            raise InputValidationError(f"Rejected target, outcome, identifier or sensitive field(s): {forbidden}.")
        unknown = sorted(set(changes) - set(model.features))
        if unknown:
            raise InputValidationError(f"Scenario field(s) are not model inputs: {unknown}.")
        hypothetical = {name: baseline_row.iloc[0][name] for name in model.features}
        hypothetical.update(changes)
        scenario_row = validate_employee_data(hypothetical, model)
    except ArtifactError as exc:
        return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    except (InputValidationError, TypeError, ValueError) as exc:
        return failure("INVALID_INPUT", str(exc))
    baseline = predict_employee(employee_data, model)
    scenario = predict_employee(hypothetical, model)
    if not baseline["success"] or not scenario["success"]:
        return failure("PREDICTION_FAILED", "Could not score baseline and hypothetical records.")
    b = baseline["data"]
    s = scenario["data"]
    diff = float(s["attrition_score"] - b["attrition_score"])
    changed = [{"feature": name, "original_value": baseline_row.iloc[0][name],
                "scenario_value": scenario_row.iloc[0][name]} for name in changes]
    data = {"scenario_id": "SCEN-" + uuid.uuid4().hex[:12].upper(),
            "record_scope": RECORD_SCOPE, "hypothetical": True,
            "scenario_changes": changes,
            "baseline_assessment": {k: b[k] for k in ("attrition_score", "classification", "threshold")},
            "scenario_assessment": {k: s[k] for k in ("attrition_score", "classification", "threshold")},
            "score_difference": diff, "absolute_score_difference": abs(diff),
            "score_difference_percentage_points": diff * 100,
            "classification_changed": b["classification"] != s["classification"],
            "changed_features": changed,
            "unchanged_features": [name for name in model.features if name not in changes],
            "interpretation": SCENARIO_NOTICE, "causal_notice": SCENARIO_NOTICE,
            "limitations": ["The dataset is synthetic and retrospective.",
                            "A lower model score is not evidence that an intervention will improve retention.",
                            "Do not use scenario results alone for employment decisions.", CAUSAL_LIMITATION]}
    return success(data, {"model_version": model.metadata["model_version"]})


def compare_scenarios(employee_data: dict, scenarios: Any, bundle: ModelBundle | None = None) -> dict:
    try:
        model = bundle or load_model()
    except ArtifactError as exc:
        return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    if isinstance(scenarios, dict):
        scenarios = [{"scenario_name": name, "changes": changes} for name, changes in scenarios.items()]
    if not isinstance(scenarios, (list, tuple)):
        return failure("INVALID_INPUT", "scenarios must be a list or name-to-changes object.")
    items = []
    for index, scenario in enumerate(scenarios, start=1):
        name = f"Scenario {index}"
        changes = scenario
        if isinstance(scenario, dict) and ("changes" in scenario or "scenario_changes" in scenario):
            name = str(scenario.get("scenario_name", name))
            changes = scenario.get("changes", scenario.get("scenario_changes"))
        result = run_scenario(employee_data, changes, model)
        items.append({"scenario_name": name, **result})
    return success({"record_scope": RECORD_SCOPE, "scenarios": items,
                    "interpretation": "Model sensitivity comparison only; the lowest score is not necessarily the best HR decision.",
                    "causal_notice": SCENARIO_NOTICE},
                   {"model_version": model.metadata["model_version"]})


def analyze_sensitivity(employee_data: dict, feature: str, candidate_values: list,
                        bundle: ModelBundle | None = None) -> dict:
    model = bundle
    if model is None:
        try:
            model = load_model()
        except ArtifactError as exc:
            return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    if feature not in model.features:
        code = "INVALID_INPUT"
        reason = "rejected target, outcome, identifier or sensitive field" if feature in REJECTED_FIELDS else "not a model feature"
        return failure(code, f"Feature {feature!r} is {reason}.")
    if not isinstance(candidate_values, (list, tuple)) or not candidate_values:
        return failure("INVALID_INPUT", "candidate_values must be a non-empty list or tuple.")
    results = []
    for value in candidate_values:
        scenario = run_scenario(employee_data, {feature: value}, model)
        if scenario["success"]:
            results.append({"candidate_value": value, "scenario_score": scenario["data"]["scenario_assessment"]["attrition_score"],
                            "score_difference": scenario["data"]["score_difference"], "valid": True, "error": None})
        else:
            results.append({"candidate_value": value, "scenario_score": None, "score_difference": None,
                            "valid": False, "error": scenario["error"]})
    scores = [row["scenario_score"] for row in results if row["valid"]]
    return success({"record_scope": RECORD_SCOPE, "feature": feature, "candidate_results": results,
                    "valid_candidate_count": len(scores),
                    "score_variation_range": max(scores) - min(scores) if scores else None,
                    "interpretation": "Model sensitivity over valid candidate values; not a causal effect or recommendation.",
                    "causal_notice": SCENARIO_NOTICE}, {"model_version": model.metadata["model_version"]})
