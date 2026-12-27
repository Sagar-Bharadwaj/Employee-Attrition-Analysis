"""Reusable backend interfaces for Employee Attrition Analysis (Stage 5)."""
from .prediction import load_model, predict_employee, predict_multiple_employees
from .explainability import explain_employee, get_global_feature_importance
from .recommendations import generate_recommendations
from .interventions import (create_retention_plan, get_retention_plan,
                            get_retention_summary, update_retention_plan, record_retention_outcome)
from .scenario_analysis import run_scenario, compare_scenarios, analyze_sensitivity
from .schemas import failure, success


def analyze_employee(employee_data: dict, include_explanation: bool = True,
                     include_recommendations: bool = False) -> dict:
    """Return authoritative ML assessment plus optional explanation/recommendation service result."""
    from .prediction import ArtifactError, load_model, predict_employee
    from .explainability import explain_employee
    from .recommendations import generate_recommendations
    try:
        bundle = load_model()
    except ArtifactError as exc:
        return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    prediction = predict_employee(employee_data, bundle)
    if not prediction["success"]:
        return prediction
    data = {"model_assessment": prediction["data"],
            "explanation": None, "recommendations": None,
            "limitations": ["The dataset is synthetic and retrospective; scores are not verified forecasts for current employees.",
                            "Model performance is modest and explanations do not establish causation.",
                            "AI recommendations require human review; interventions are not proven retention strategies.",
                            "What-if scenarios are model sensitivity experiments, not causal effects.",
                            "Model predictions must never be used alone for employment decisions."],
            "human_review_required": True}
    if include_explanation:
        explanation = explain_employee(employee_data, bundle)
        data["explanation"] = explanation.get("data") if explanation["success"] else explanation
    if include_recommendations:
        recommendation = generate_recommendations(employee_data, bundle)
        data["recommendations"] = recommendation.get("data") if recommendation["success"] else recommendation
    return success(data, {"model_version": bundle.metadata["model_version"],
                          "record_scope": prediction["data"]["record_scope"]})


__all__ = ["load_model", "predict_employee", "predict_multiple_employees", "explain_employee",
           "generate_recommendations", "create_retention_plan", "update_retention_plan",
           "get_retention_plan", "get_retention_summary", "record_retention_outcome",
           "get_global_feature_importance", "run_scenario", "compare_scenarios",
           "analyze_sensitivity", "analyze_employee"]
