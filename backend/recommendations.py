"""Optional Google Gemini recommendation integration with ML-authoritative checks."""
from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone

from .explainability import explain_employee
from .prediction import ArtifactError, ModelBundle, load_model, predict_employee
from .schemas import failure, success

TOP_FIELDS = {"employee_record_id", "model_assessment", "key_observations", "areas_to_investigate",
              "recommended_interventions", "additional_information_needed", "limitations", "human_review_required"}
SCHEMA = {
    "type": "object", "required": sorted(TOP_FIELDS), "additionalProperties": False,
    "properties": {
        "employee_record_id": {"type": "string"},
        "model_assessment": {"type": "object", "required": ["attrition_score", "classification", "threshold", "interpretation"],
            "properties": {"attrition_score": {"type": "number"}, "classification": {"type": "integer", "enum": [0, 1]},
                "threshold": {"type": "number"}, "interpretation": {"type": "string"}}},
        "key_observations": {"type": "array", "items": {"type": "object", "required": ["feature", "observed_value", "model_contribution", "interpretation"],
            "properties": {"feature": {"type": "string"}, "observed_value": {"type": "string"},
                "model_contribution": {"type": "number"}, "interpretation": {"type": "string"}}}},
        "areas_to_investigate": {"type": "array", "items": {"type": "object", "required": ["area", "reason", "questions_for_hr"],
            "properties": {"area": {"type": "string"}, "reason": {"type": "string"},
                "questions_for_hr": {"type": "array", "items": {"type": "string"}}}}},
        "recommended_interventions": {"type": "array", "items": {"type": "object", "required": ["category", "action", "objective", "suggested_follow_up_days", "priority", "rationale"],
            "properties": {"category": {"type": "string"}, "action": {"type": "string"}, "objective": {"type": "string"},
                "suggested_follow_up_days": {"type": "integer"}, "priority": {"type": "string", "enum": ["Low", "Medium", "High"]},
                "rationale": {"type": "string"}}}},
        "additional_information_needed": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "human_review_required": {"type": "boolean", "enum": [True]},
    },
}


def _validate_recommendation(raw: str | dict, assessment: dict, evidence: dict) -> dict:
    if isinstance(raw, str):
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            raise ValueError("Gemini did not return valid JSON.") from None
    elif isinstance(raw, dict):
        result = json.loads(json.dumps(raw, allow_nan=False))
    else:
        raise TypeError("Recommendation response must be a JSON object or string.")
    if set(result) != TOP_FIELDS:
        raise ValueError("Recommendation response has missing or unsupported top-level fields.")
    returned = result.get("model_assessment")
    if not isinstance(result["employee_record_id"], str) or not result["employee_record_id"].strip():
        raise ValueError("employee_record_id must be non-empty text.")
    if not isinstance(returned, dict) or set(returned) != {"attrition_score", "classification", "threshold", "interpretation"}:
        raise ValueError("Recommendation model assessment is malformed.")
    for key in ("attrition_score", "threshold"):
        if isinstance(returned[key], bool) or not isinstance(returned[key], (int, float)) or not math.isfinite(float(returned[key])) or not 0 <= float(returned[key]) <= 1:
            raise ValueError(f"Recommendation {key} is invalid.")
        if not math.isclose(float(returned[key]), float(assessment[key]), rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Recommendation changed the ML {key}.")
    if type(returned["classification"]) is not int or returned["classification"] not in (0, 1):
        raise ValueError("Recommendation classification must be integer 0 or 1.")
    if returned["classification"] != int(float(returned["attrition_score"]) >= float(returned["threshold"])):
        raise ValueError("Recommendation classification is inconsistent with score and threshold.")
    if not isinstance(returned["interpretation"], str) or not returned["interpretation"].strip():
        raise ValueError("Recommendation assessment interpretation must be non-empty text.")
    if returned["classification"] != assessment["classification"]:
        raise ValueError("Recommendation changed the ML classification.")
    if result.get("human_review_required") is not True:
        raise ValueError("human_review_required must be true.")
    for key in ("key_observations", "areas_to_investigate", "recommended_interventions"):
        if not isinstance(result[key], list):
            raise ValueError(f"{key} must be a list.")
    evidence_features = {item["feature"]: item for item in evidence["contributions"]}
    for observation in result["key_observations"]:
        if not isinstance(observation, dict) or set(observation) != {"feature", "observed_value", "model_contribution", "interpretation"}:
            raise ValueError("Malformed key observation.")
        if not all(isinstance(observation[key], str) and observation[key].strip()
                   for key in ("feature", "observed_value", "interpretation")):
            raise ValueError("Observation text fields must be non-empty strings.")
        if isinstance(observation["model_contribution"], bool) or not isinstance(observation["model_contribution"], (int, float)) or not math.isfinite(float(observation["model_contribution"])):
            raise ValueError("Observation contribution must be finite numeric data.")
        actual = evidence_features.get(observation["feature"])
        if actual is None or observation["observed_value"] != str(actual["observed_value"]):
            raise ValueError("Observation cites an unsupported feature or value.")
        if not math.isclose(float(observation["model_contribution"]), actual["model_contribution"], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Observation contribution differs from computed model evidence.")
    for area in result["areas_to_investigate"]:
        if not isinstance(area, dict) or set(area) != {"area", "reason", "questions_for_hr"}:
            raise ValueError("Malformed investigation area.")
        if not all(isinstance(area[key], str) and area[key].strip() for key in ("area", "reason")):
            raise ValueError("Investigation area and reason must be non-empty strings.")
        if not isinstance(area["questions_for_hr"], list) or not all(isinstance(q, str) and q.strip() for q in area["questions_for_hr"]):
            raise ValueError("questions_for_hr must be a list of non-empty strings.")
        if not any(feature.lower() in area["reason"].lower() for feature in evidence_features):
            raise ValueError("Investigation reason must cite a supplied model feature.")
    for item in result["recommended_interventions"]:
        required = {"category", "action", "objective", "suggested_follow_up_days", "priority", "rationale"}
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("Malformed recommended intervention.")
        if not all(isinstance(item[key], str) and item[key].strip()
                   for key in ("category", "action", "objective", "priority", "rationale")):
            raise ValueError("Intervention text fields must be non-empty strings.")
        if type(item["suggested_follow_up_days"]) is not int or item["suggested_follow_up_days"] <= 0:
            raise ValueError("suggested_follow_up_days must be a positive integer.")
        if item["priority"] not in {"Low", "Medium", "High"}:
            raise ValueError("Intervention priority must be Low, Medium or High.")
        if not re.search(r"\b(voluntary|optional|offer|invite)\b", item.get("action", ""), re.I):
            raise ValueError("Interventions must be framed as voluntary offers.")
        rationale = item.get("rationale", "").lower()
        if not any(feature.lower() in rationale for feature in evidence_features):
            raise ValueError("Intervention rationale must cite a model input feature.")
        if not any(term in rationale for term in ("not evidence", "not proof", "does not establish", "reason to investigate")):
            raise ValueError("Intervention rationale must distinguish evidence from fact or cause.")
    for field in ("additional_information_needed", "limitations"):
        if not isinstance(result[field], list) or not all(isinstance(item, str) and item.strip() for item in result[field]):
            raise ValueError(f"{field} must be a list of non-empty strings.")
    narrative = json.dumps(result, ensure_ascii=False).lower()
    if re.search(r"\b(plans to resign|intends to resign|will resign|will quit|is dissatisfied|is underpaid)\b", narrative):
        raise ValueError("Recommendation contains unsupported employee claims.")
    if re.search(r"\b(terminate|fire|demote|discipline|punish|reduce pay)\b", narrative):
        raise ValueError("Recommendation contains an adverse employment action.")
    limitations = " ".join(result["limitations"]).lower()
    if "synthetic" not in limitations or "retrospective" not in limitations or "caus" not in limitations:
        raise ValueError("Limitations must disclose synthetic, retrospective and non-causal scope.")
    # Python prediction remains authoritative after equality checks.
    result["model_assessment"] = {**result["model_assessment"], **assessment}
    return result


def _evidence(employee_data: dict, bundle: ModelBundle | None = None) -> tuple[dict, dict]:
    prediction = predict_employee(employee_data, bundle)
    explanation = explain_employee(employee_data, bundle, permutations_per_reference=2)
    if not prediction["success"]:
        raise ValueError(prediction["error"]["message"])
    if not explanation["success"]:
        raise ValueError(explanation["error"]["message"])
    assessment = {key: prediction["data"][key] for key in ("attrition_score", "classification", "threshold")}
    evidence = explanation["data"]
    evidence["observations"] = [{"feature": item["feature"], "observed_value": str(item["observed_value"]),
                                  "model_contribution": item["model_contribution"]}
                                 for item in evidence["contributions"]]
    return assessment, evidence


def generate_recommendations(employee_data: dict, bundle: ModelBundle | None = None) -> dict:
    """Call Gemini only when configured; never return fabricated recommendations."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return failure("SERVICE_UNAVAILABLE", "GEMINI_API_KEY is not configured; no Gemini request was made.",
                       {"service": "gemini", "genuine_gemini_output": False})
    try:
        from google import genai
    except ImportError:
        return failure("SERVICE_UNAVAILABLE", "Install google-genai to enable genuine Gemini recommendations.",
                       {"service": "gemini", "genuine_gemini_output": False})
    try:
        model = bundle or load_model()
    except ArtifactError as exc:
        return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    try:
        assessment, evidence = _evidence(employee_data, model)
    except (TypeError, ValueError) as exc:
        return failure("INVALID_INPUT", str(exc))
    try:
        client = genai.Client(api_key=key)
        listed = list(client.models.list())
        candidates = []
        for item in listed:
            name = getattr(item, "name", None) or (item.get("name") if isinstance(item, dict) else None)
            actions = getattr(item, "supported_actions", None) or (item.get("supported_actions") if isinstance(item, dict) else None)
            if name and str(name).removeprefix("models/").lower().startswith("gemini"):
                if actions and not any("generatecontent" in str(action).replace("_", "").lower() for action in actions):
                    continue
                candidates.append(str(name).removeprefix("models/"))
        preferred = os.environ.get("GEMINI_MODEL")
        model_name = preferred if preferred in candidates else (sorted(candidates)[0] if candidates else None)
        if not model_name:
            return failure("SERVICE_UNAVAILABLE", "No available Gemini text-generation model was listed.",
                           {"service": "gemini", "genuine_gemini_output": False})
        prompt = ("Return the required JSON only. Use anonymous evidence and computed contributions only. "
                  "Do not assert employee intent, dissatisfaction, performance problems or causes. Actions must be "
                  "voluntary invitations, never employment decisions. Cite model features and say contributions are "
                  "not proof or evidence of a cause. Require human review. Copy this model assessment exactly: "
                  + json.dumps(assessment) + "\nEvidence: " + json.dumps(evidence, ensure_ascii=False))
        interaction = client.interactions.create(model=model_name, input=prompt,
            response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA}, store=False)
        raw = getattr(interaction, "output_text", None)
        recommendation = _validate_recommendation(raw, assessment, evidence)
        return success({"recommendation": recommendation, "generation_source": "gemini_api",
                        "genuine_gemini_output": True, "model_name": model_name,
                        "record_scope": "Anonymous synthetic record; retrospective, not a verified current employee."},
                       {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "service": "gemini"})
    except Exception:
        return failure("SERVICE_UNAVAILABLE", "Gemini request failed or returned invalid output; no key or response was logged.",
                       {"service": "gemini", "genuine_gemini_output": False})
    finally:
        close = getattr(locals().get("client"), "close", None)
        if callable(close):
            close()
