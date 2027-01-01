"""Contract, schema, privacy, and notebook-independence checks."""
import json
import inspect
import os
import subprocess
import sys
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import backend
from jsonschema import Draft202012Validator, FormatChecker, RefResolver

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = ROOT / "integration"
SCHEMA_DIR = INTEGRATION / "schemas"
EXAMPLE_DIR = INTEGRATION / "examples"
SCHEMAS = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in SCHEMA_DIR.glob("*.json")}
EXAMPLE_SCHEMA = {
    "single_prediction.json": "prediction_response.schema.json",
    "batch_prediction.json": "batch_prediction_response.schema.json",
    "employee_explanation.json": "explainability_response.schema.json",
    "hr_recommendation.json": "hr_recommendation_response.schema.json",
    "retention_intervention_plan.json": "retention_intervention_plan.schema.json",
    "intervention_tracking_update.json": "intervention_tracking_update_response.schema.json",
    "what_if_scenario.json": "what_if_scenario_response.schema.json",
    "scenario_comparison.json": "scenario_comparison_response.schema.json",
    "error_response.json": "error_response.schema.json",
}


def validate_example(instance, schema_name):
    schema = SCHEMAS[schema_name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        resolver = RefResolver(base_uri=SCHEMA_DIR.as_uri() + "/", referrer=schema,
                               store={**SCHEMAS, **{(SCHEMA_DIR / name).as_uri(): value for name, value in SCHEMAS.items()}})
        Draft202012Validator(schema, resolver=resolver, format_checker=FormatChecker()).validate(instance)


class IntegrationTests(unittest.TestCase):
    def test_all_documented_functions_exist(self):
        manifest = json.loads((INTEGRATION / "documentation/backend_functions.json").read_text(encoding="utf-8"))
        for item in manifest["functions"]:
            with self.subTest(function=item["name"]):
                function = getattr(backend, item["name"], None)
                self.assertTrue(callable(function))
                self.assertEqual(list(inspect.signature(function).parameters), item["parameter_names"])

    def test_all_schemas_are_valid_json_schema(self):
        self.assertGreaterEqual(len(SCHEMAS), 10)
        for name, schema in SCHEMAS.items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)

    def test_every_example_matches_its_schema(self):
        self.assertEqual(set(EXAMPLE_SCHEMA), {p.name for p in EXAMPLE_DIR.glob("*.json")})
        for example, schema in EXAMPLE_SCHEMA.items():
            with self.subTest(example=example):
                validate_example(json.loads((EXAMPLE_DIR / example).read_text(encoding="utf-8")), schema)

    def test_all_schemas_match_actual_backend_examples(self):
        employee = json.loads((ROOT / "backend/artifacts/notebook_prediction_fixtures.json").read_text(encoding="utf-8"))["records"][0]["employee_data"]
        validate_example(employee, "employee_prediction_input.schema.json")
        validate_example([employee], "batch_prediction_input.schema.json")
        request = {"employee_data": employee, "changes": {"JobLevel": 2}}
        validate_example(request, "what_if_scenario_input.schema.json")
        update = {"plan_id": "PLAN-ABC123", "intervention_id": "INT-CAREER-01", "status": "Approved", "approved_by": "HR reviewer"}
        validate_example(update, "intervention_tracking_update.schema.json")
        outcome = {"plan_id": "PLAN-ABC123", "intervention_id": "INT-CAREER-01", "outcome": {"employee_participation": "Not recorded"}}
        validate_example(outcome, "intervention_outcome_input.schema.json")

    def test_prediction_example_matches_live_backend(self):
        example = json.loads((EXAMPLE_DIR / "single_prediction.json").read_text(encoding="utf-8"))
        input_data = json.loads((ROOT / "backend/artifacts/notebook_prediction_fixtures.json").read_text(encoding="utf-8"))["records"][0]["employee_data"]
        live = backend.predict_employee(input_data)
        self.assertTrue(live["success"])
        self.assertEqual(example["data"]["attrition_score"], live["data"]["attrition_score"])
        self.assertEqual(example["data"]["classification"], live["data"]["classification"])

    def test_invalid_input_error_is_documented_and_actual(self):
        result = backend.predict_employee({"Age": 33})
        self.assertFalse(result["success"])
        self.assertEqual(result["error"]["code"], "INVALID_INPUT")
        example = json.loads((EXAMPLE_DIR / "error_response.json").read_text(encoding="utf-8"))
        self.assertEqual(example["error"]["code"], "INVALID_INPUT")

    def test_missing_gemini_does_not_break_prediction(self):
        fixture = json.loads((ROOT / "backend/artifacts/notebook_prediction_fixtures.json").read_text(encoding="utf-8"))["records"][0]["employee_data"]
        with patch.dict(os.environ, {}, clear=True):
            recommendation = backend.generate_recommendations(fixture)
            prediction = backend.predict_employee(fixture)
        self.assertFalse(recommendation["success"])
        self.assertEqual(recommendation["error"]["code"], "SERVICE_UNAVAILABLE")
        self.assertTrue(prediction["success"])
        self.assertFalse(json.loads((EXAMPLE_DIR / "hr_recommendation.json").read_text(encoding="utf-8"))["metadata"]["genuine_gemini_output"])

    def test_model_loads_in_fresh_process_without_notebook(self):
        code = "from backend import load_model; print(load_model().metadata['model_version'])"
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), "employee-attrition-gb-1.0.0")

    def test_no_sensitive_fields_or_credentials_in_integration_exports(self):
        forbidden_keys = {"EmployeeID", "FirstName", "LastName", "Email", "Age", "Gender", "Ethnicity",
                          "AttritionFlag", "ActualAttritionFlag", "TerminationDate", "GEMINI_API_KEY_VALUE"}
        for path in INTEGRATION.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".md"}:
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("AIza", text)
                if path.suffix == ".json":
                    value = json.loads(text)
                    def walk(node):
                        if isinstance(node, dict):
                            for key, child in node.items():
                                self.assertNotIn(key, forbidden_keys)
                                walk(child)
                        elif isinstance(node, list):
                            for child in node: walk(child)
                    walk(value)

    def test_examples_mark_provenance_and_hypothetical_scope(self):
        recommendation = json.loads((EXAMPLE_DIR / "hr_recommendation.json").read_text(encoding="utf-8"))
        self.assertFalse(recommendation["success"])
        plan = json.loads((EXAMPLE_DIR / "retention_intervention_plan.json").read_text(encoding="utf-8"))
        self.assertFalse(plan["data"]["source_recommendation"]["genuine_gemini_output"])
        self.assertEqual(plan["data"]["proposed_interventions"][0]["status"], "Proposed")
        scenario = json.loads((EXAMPLE_DIR / "what_if_scenario.json").read_text(encoding="utf-8"))
        self.assertTrue(scenario["data"]["hypothetical"])
        self.assertIn("not evidence", scenario["data"]["causal_notice"])

    def test_no_backend_http_endpoints_added(self):
        self.assertFalse((ROOT / "backend/api.py").exists())
        self.assertFalse((ROOT / "backend/app.py").exists())
        for path in (ROOT / "backend").glob("*.py"):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn("from flask import", source, path.name)
            self.assertNotIn("from fastapi import", source, path.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
