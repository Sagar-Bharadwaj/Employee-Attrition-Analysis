"""Run: python -m unittest discover -s dashboard/tests -v"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))

import analytics  # noqa: E402
import service  # noqa: E402
from app import _SESSION_STORE, app  # noqa: E402
from backend import create_retention_plan  # noqa: E402

FORM = {"JobTitle": "HR Coordinator", "LocationName": "Phoenix", "WorkerType": "Employee",
        "EmploymentType": "Regular", "FTE": "1.0", "RemoteStatus": "Onsite"}


def example(name):
    """Published backend example envelope, used only to test page rendering."""
    return json.loads((ROOT / "integration" / "examples" / name).read_text(encoding="utf-8"))


def sample_recommendation(genuine=False):
    return {
        "success": True,
        "data": {
            "genuine_gemini_output": genuine,
            "model_name": "gemini-test" if genuine else None,
            "recommendation": {
                "employee_record_id": "ANONYMOUS-TEST",
                "human_review_required": True,
                "model_assessment": {"attrition_score": 0.141, "classification": 1, "threshold": 0.1},
                "key_observations": [
                    {"feature": "JobLevel", "observed_value": "2", "model_contribution": 0.02,
                     "interpretation": "Model contribution only."}
                ],
                "recommended_interventions": [
                    {"category": "Career Development", "priority": "Medium",
                     "action": "Offer a voluntary career discussion.",
                     "rationale": "JobLevel is not evidence of a cause."}
                ],
                "areas_to_investigate": [],
                "additional_information_needed": ["Employee-stated career goals."],
                "limitations": ["Synthetic dataset; retrospective model."],
            },
        },
    }


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.client.get("/")
        with self.client.session_transaction() as s:
            self.csrf = s["csrf"]
            self.sid = s["sid"]

    def post(self, url, data):
        return self.client.post(url, data={**data, "csrf": self.csrf})

    def set_baseline(self):
        _SESSION_STORE[self.sid]["record"] = service.record_from_form(FORM)

    def test_pages_render(self):
        for url in ("/", "/workforce", "/assessment", "/importance", "/recommendations",
                    "/plans", "/whatif", "/methodology"):
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_totals_match_source(self):
        t = analytics.totals(analytics.workforce())
        self.assertEqual((t["total"], t["active"], t["terminated"]), (10000, 9087, 913))

    def test_small_groups_hidden_and_filters(self):
        chart = analytics.breakdown(analytics.workforce(), "JobLevel")
        self.assertTrue(all(r["count"] >= analytics.MIN_GROUP for r in chart["rows"]))
        self.assertEqual(analytics.totals(analytics.filtered({"DepartmentName": "Legal"}))["total"], 122)

    def test_pie_slices_add_up(self):
        frame = analytics.workforce()
        self.assertEqual(analytics.status_pie(frame)["total"], 10000)
        chart = analytics.terminations_pie(frame, "DepartmentName")
        self.assertEqual(chart["total"], 913)
        self.assertEqual(len(chart["slices"]), 6)
        self.assertEqual(chart["slices"][-1]["label"], "Other")

    def test_only_safe_columns_loaded(self):
        from backend.config import REJECTED_FIELDS
        self.assertEqual(set(analytics.workforce().columns) & REJECTED_FIELDS, {"AttritionFlag"})

    def test_record_has_exactly_the_model_inputs(self):
        record = service.record_from_form(FORM)
        self.assertEqual(set(record), set(service.constraints()))
        self.assertEqual(record["DepartmentName"], "HR")

    def test_post_without_token_is_rejected(self):
        self.assertEqual(self.client.post("/assessment", data=FORM).status_code, 400)

    def test_assessment_renders_success(self):
        with patch("app.backend.predict_employee", return_value=example("single_prediction.json")), \
             patch("app.backend.explain_employee", return_value=example("employee_explanation.json")):
            page = self.post("/assessment", FORM).get_data(as_text=True)
        self.assertIn("0.1410", page)
        self.assertIn("What contributed to this score", page)

    def test_assessment_does_not_store_record_in_client_cookie(self):
        with patch("app.backend.predict_employee", return_value=example("single_prediction.json")), \
             patch("app.backend.explain_employee", return_value=example("employee_explanation.json")):
            self.post("/assessment", FORM)
        with self.client.session_transaction() as s:
            self.assertNotIn("record", s)
            self.assertNotIn("plans", s)
        self.assertEqual(_SESSION_STORE[self.sid]["record"]["JobTitle"], FORM["JobTitle"])

    def test_live_backend_prediction_integration(self):
        fixture = json.loads((ROOT / "backend/artifacts/notebook_prediction_fixtures.json").read_text(encoding="utf-8"))["records"][0]
        emp = fixture["employee_data"]
        live_form = {k: str(emp[k]) for k in service.CHOSEN}
        page = self.post("/assessment", live_form).get_data(as_text=True)
        self.assertIn(f"{fixture['expected_attrition_score']:.4f}", page)
        self.assertIn("What contributed to this score", page)

    def test_model_failure_shows_safe_error(self):
        failed = {"success": False, "data": None, "metadata": {},
                  "error": {"code": "INCOMPATIBLE_ARTIFACT", "message": "/secret/path"}}
        with patch("app.backend.predict_employee", return_value=failed):
            page = self.post("/assessment", FORM).get_data(as_text=True)
        self.assertIn("INCOMPATIBLE_ARTIFACT", page)
        self.assertNotIn("/secret/path", page)

    def test_scenario_results_render(self):
        self.set_baseline()
        with patch("app.backend.compare_scenarios", return_value=example("scenario_comparison.json")):
            response = self.post("/whatif", {"action": "compare", "s1_RemoteStatus": "Remote"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Scenario results", response.get_data(as_text=True))

    def test_sensitivity_renders(self):
        self.set_baseline()
        result = {"success": True, "data": {"feature": "JobLevel", "candidate_results": [
            {"valid": True, "candidate_value": 2, "scenario_score": 0.1, "score_difference": -0.02}]}}
        with patch("app.backend.analyze_sensitivity", return_value=result):
            page = self.post("/whatif", {"action": "sensitivity", "feature": "JobLevel"}).get_data(as_text=True)
        self.assertIn("-0.0200", page)

    def test_recommendation_without_checkbox_does_not_create_plan(self):
        self.set_baseline()
        with patch("app.backend.generate_recommendations", return_value=sample_recommendation(False)), \
             patch("app.backend.create_retention_plan") as create_mock:
            page = self.post("/recommendations", {}).get_data(as_text=True)
        create_mock.assert_not_called()
        self.assertIn("Not verified as Gemini output", page)
        self.assertIn("Key observations", page)
        self.assertIn("Additional information needed", page)
        self.assertIn("Employee-stated career goals.", page)

    def test_recommendation_with_checkbox_creates_plan_and_confirms(self):
        self.set_baseline()
        with patch("app.backend.generate_recommendations", return_value=sample_recommendation(True)):
            page = self.post("/recommendations", {"save_plan": "1"}).get_data(as_text=True)
        self.assertEqual(len(_SESSION_STORE[self.sid]["plans"]), 1)
        plan_id = _SESSION_STORE[self.sid]["plans"][0]
        self.assertIn(plan_id, page)
        self.assertIn("View retention plans", page)

    def test_plan_status_and_outcome_workflow(self):
        created = create_retention_plan(sample_recommendation(True)["data"]["recommendation"])
        self.assertTrue(created["success"])
        plan_id = created["data"]["plan_id"]
        intervention_id = created["data"]["proposed_interventions"][0]["intervention_id"]
        _SESSION_STORE[self.sid]["plans"].append(plan_id)

        # Proposed -> Pending Approval
        resp = self.post(f"/plans/{plan_id}/{intervention_id}/status", {"status": "Pending Approval"})
        self.assertEqual(resp.status_code, 302)
        plans_page = self.client.get("/plans").get_data(as_text=True)
        self.assertIn("Status updated.", plans_page)
        self.assertIn("data-approval-field", plans_page)

        # Pending Approval -> Approved requires approved_by
        self.post(f"/plans/{plan_id}/{intervention_id}/status", {"status": "Approved"})
        self.assertIn("reviewer", self.client.get("/plans").get_data(as_text=True).lower())

        # Pending Approval -> Approved with reviewer
        self.post(f"/plans/{plan_id}/{intervention_id}/status",
                  {"status": "Approved", "approved_by": "HR Reviewer"})
        self.assertIn("Status updated.", self.client.get("/plans").get_data(as_text=True))

        # Approved -> In Progress -> record outcome
        self.post(f"/plans/{plan_id}/{intervention_id}/status", {"status": "In Progress"})
        self.assertIn("Status updated.", self.client.get("/plans").get_data(as_text=True))

        self.post(f"/plans/{plan_id}/{intervention_id}/outcome",
                  {"employee_participation": "Participated", "hr_observations": "Attended session."})
        self.assertIn("Observation recorded.", self.client.get("/plans").get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
