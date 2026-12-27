"""Standard-library offline tests for the serialized backend."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import (analyze_employee, analyze_sensitivity, compare_scenarios,
                     create_retention_plan, explain_employee, generate_recommendations,
                     get_global_feature_importance, get_retention_plan, get_retention_summary, load_model, predict_employee,
                     predict_multiple_employees, run_scenario, update_retention_plan)
from backend.interventions import STATUSES
from backend.prediction import ArtifactError, load_model as load_model_at
from backend.recommendations import _validate_recommendation

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "backend" / "artifacts" / "notebook_prediction_fixtures.json"
FIXTURES = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["records"]
BUNDLE = load_model()
EMPLOYEE = FIXTURES[0]["employee_data"]


def _alternate(feature, current):
    constraint = BUNDLE.constraints[feature]
    if constraint["kind"] == "boolean":
        return not current
    if constraint["kind"] == "categorical":
        return next(value for value in constraint["accepted_values"] if value != current)
    values = constraint.get("accepted_values", [constraint["minimum"], constraint["maximum"]])
    return next(value for value in values if value != current)


class BackendTests(unittest.TestCase):
    def test_model_artifact_saved_and_metadata_consistent(self):
        self.assertTrue((ROOT / "backend/artifacts/attrition_model_v1.joblib").is_file())
        metadata = json.loads((ROOT / "backend/artifacts/model_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["model_version"], BUNDLE.metadata["model_version"])
        self.assertEqual(metadata["threshold"], BUNDLE.threshold)
        self.assertEqual(metadata["features"], BUNDLE.features)

    def test_load_in_fresh_python_process(self):
        code = "from backend import load_model; b=load_model(); print(b.metadata['model_version'], len(b.features), b.threshold)"
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), f"{BUNDLE.metadata['model_version']} {len(BUNDLE.features)} {BUNDLE.threshold}")

    def test_prediction_matches_all_notebook_fixtures(self):
        for fixture in FIXTURES:
            result = predict_employee(fixture["employee_data"], BUNDLE)
            self.assertTrue(result["success"])
            self.assertAlmostEqual(result["data"]["attrition_score"], fixture["expected_attrition_score"], delta=1e-12)
            self.assertEqual(result["data"]["classification"], fixture["expected_classification"])
            self.assertEqual(result["data"]["threshold"], fixture["threshold"])

    def test_threshold_and_classification_consistency(self):
        result = predict_employee(EMPLOYEE, BUNDLE)
        self.assertEqual(result["data"]["classification"], int(result["data"]["attrition_score"] >= BUNDLE.threshold))

    def test_batch_prediction_preserves_per_record_errors(self):
        result = predict_multiple_employees([EMPLOYEE, {"Age": 44}], BUNDLE)
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["successful_count"], 1)
        self.assertEqual(result["data"]["failed_count"], 1)
        self.assertEqual(result["data"]["records"][1]["error"]["code"], "INVALID_INPUT")

    def test_missing_feature_rejected(self):
        result = predict_employee({k: v for k, v in EMPLOYEE.items() if k != BUNDLE.features[0]}, BUNDLE)
        self.assertFalse(result["success"])
        self.assertEqual(result["error"]["code"], "INVALID_INPUT")
        self.assertIn(BUNDLE.features[0], result["error"]["message"])

    def test_target_identifier_and_sensitive_fields_rejected(self):
        for field, value in [("AttritionFlag", 1), ("ActualAttritionFlag", 0), ("EmployeeID", "x"),
                             ("Age", 42), ("Gender", "x")]:
            with self.subTest(field=field):
                result = predict_employee({**EMPLOYEE, field: value}, BUNDLE)
                self.assertFalse(result["success"])
                self.assertEqual(result["error"]["code"], "INVALID_INPUT")

    def test_no_model_retraining_on_prediction(self):
        with patch.object(BUNDLE.model, "fit", side_effect=AssertionError("fit must not be called")):
            self.assertTrue(predict_employee(EMPLOYEE, BUNDLE)["success"])

    def test_explanation_integrates_and_reconstructs_score(self):
        result = explain_employee(EMPLOYEE, BUNDLE, permutations_per_reference=2)
        self.assertTrue(result["success"])
        data = result["data"]
        contribution_sum = sum(item["model_contribution"] for item in data["contributions"])
        self.assertLess(abs(data["predicted_attrition_score"] - data["base_positive_class_score"] - contribution_sum), 1e-8)
        self.assertIn("do not establish causes", data["interpretation"])

    def test_gemini_unavailable_is_graceful_and_never_mocked(self):
        with patch.dict(os.environ, {}, clear=True):
            result = generate_recommendations(EMPLOYEE, BUNDLE)
        self.assertFalse(result["success"])
        self.assertEqual(result["error"]["code"], "SERVICE_UNAVAILABLE")
        self.assertFalse(result["metadata"]["genuine_gemini_output"])

    def test_mocked_recommendation_validation_only(self):
        prediction = predict_employee(EMPLOYEE, BUNDLE)["data"]
        explanation = explain_employee(EMPLOYEE, BUNDLE, permutations_per_reference=2)["data"]
        item = explanation["contributions"][0]
        response = {
            "employee_record_id": "ANONYMOUS-TEST",
            "model_assessment": {"attrition_score": prediction["attrition_score"],
                "classification": prediction["classification"], "threshold": prediction["threshold"],
                "interpretation": "Existing retrospective model assessment."},
            "key_observations": [{"feature": item["feature"], "observed_value": str(item["observed_value"]),
                "model_contribution": item["model_contribution"],
                "interpretation": "This is a model contribution, not an established fact."}],
            "areas_to_investigate": [],
            "recommended_interventions": [{"category": "Career Development", "action": "Offer a voluntary career discussion.",
                "objective": "Ask about employee-stated development interests.", "suggested_follow_up_days": 30,
                "priority": "Medium", "rationale": f"{item['feature']} is a model contribution, not evidence of a cause."}],
            "additional_information_needed": [],
            "limitations": ["Synthetic dataset.", "Retrospective record.", "Contributions do not establish causation."],
            "human_review_required": True,
        }
        validated = _validate_recommendation(response, prediction, explanation)
        self.assertTrue(validated["human_review_required"])
        tampered = json.loads(json.dumps(response))
        tampered["model_assessment"]["attrition_score"] += 0.01
        with self.assertRaises(ValueError):
            _validate_recommendation(tampered, prediction, explanation)

    def test_intervention_integration_requires_human_approval(self):
        recommendation = {"employee_record_id": "ANONYMOUS-TEST", "human_review_required": True,
            "model_assessment": {"attrition_score": 0.2, "classification": 1, "threshold": 0.1},
            "recommended_interventions": [{"category": "Career Development", "action": "Offer a voluntary discussion."}]}
        created = create_retention_plan(recommendation)
        self.assertTrue(created["success"])
        plan = created["data"]
        item = plan["proposed_interventions"][0]
        self.assertEqual(item["status"], "Proposed")
        self.assertFalse(update_retention_plan(plan["plan_id"], item["intervention_id"], "Approved")["success"])
        self.assertTrue(update_retention_plan(plan["plan_id"], item["intervention_id"], "Pending Approval")["success"])
        self.assertTrue(update_retention_plan(plan["plan_id"], item["intervention_id"], "Approved", "HR Reviewer")["success"])
        self.assertTrue(get_retention_plan(plan["plan_id"])["success"])
        summary = get_retention_summary(plan["plan_id"])
        self.assertTrue(summary["success"])
        self.assertFalse(summary["data"]["causal_effectiveness_claim"])
        self.assertIn("Approved", STATUSES)

    def test_global_feature_importance_artifact(self):
        result = get_global_feature_importance()
        self.assertTrue(result["success"])
        self.assertTrue(result["data"]["features"])

    def test_scenario_integration_and_json_serialization(self):
        value = _alternate("JobLevel", EMPLOYEE["JobLevel"])
        result = run_scenario(EMPLOYEE, {"JobLevel": value}, BUNDLE)
        self.assertTrue(result["success"])
        self.assertTrue(result["data"]["hypothetical"])
        self.assertIn("not evidence", result["data"]["interpretation"])
        json.dumps(result, allow_nan=False)

    def test_scenario_comparison_handles_invalid_scenario(self):
        result = compare_scenarios(EMPLOYEE, [
            {"scenario_name": "valid", "changes": {"JobLevel": _alternate("JobLevel", EMPLOYEE["JobLevel"])}},
            {"scenario_name": "invalid", "changes": {"Age": 45}},
        ], BUNDLE)
        self.assertTrue(result["success"])
        self.assertTrue(result["data"]["scenarios"][0]["success"])
        self.assertFalse(result["data"]["scenarios"][1]["success"])

    def test_sensitivity_analysis(self):
        values = BUNDLE.constraints["JobLevel"]["accepted_values"][:3]
        result = analyze_sensitivity(EMPLOYEE, "JobLevel", values, BUNDLE)
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["valid_candidate_count"], len(values))

    def test_unified_analysis_without_gemini(self):
        with patch.dict(os.environ, {}, clear=True):
            result = analyze_employee(EMPLOYEE, include_explanation=False, include_recommendations=True)
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["model_assessment"]["threshold"], BUNDLE.threshold)
        self.assertTrue(result["data"]["human_review_required"])
        self.assertEqual(result["data"]["recommendations"]["error"]["code"], "SERVICE_UNAVAILABLE")

    def test_missing_artifact_error(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ArtifactError):
                load_model_at(folder)

    def test_json_response_schemas_are_serializable(self):
        result = predict_multiple_employees([EMPLOYEE], BUNDLE)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
