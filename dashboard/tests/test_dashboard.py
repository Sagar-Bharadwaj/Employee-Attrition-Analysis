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
        self.assertFalse(t["suppressed"])
        self.assertFalse(t["outcome_suppressed"])

    def test_small_groups_hidden_and_filters(self):
        chart = analytics.breakdown(analytics.workforce(), "JobLevel")
        self.assertTrue(all(r["count"] >= analytics.MIN_GROUP for r in chart["rows"]))
        self.assertEqual(analytics.totals(analytics.filtered({"DepartmentName": "Legal"}))["total"], 122)

    def test_small_overall_and_outcome_subgroups_suppressed(self):
        import pandas as pd

        # Fewer than 10 total records
        tiny = pd.DataFrame({"AttritionFlag": [0, 0, 1, 0, 0]})
        t_tiny = analytics.totals(tiny)
        self.assertTrue(t_tiny["suppressed"])
        self.assertIsNone(t_tiny["total"])
        self.assertIsNone(t_tiny["active"])
        self.assertIsNone(t_tiny["terminated"])
        self.assertIsNone(t_tiny["share"])
        self.assertTrue(analytics.status_pie(tiny)["suppressed"])

        # >= 10 total, but terminated < 10 -> suppress both active & terminated
        small_term = pd.DataFrame({"AttritionFlag": [1, 1] + [0] * 18})
        t_term = analytics.totals(small_term)
        self.assertFalse(t_term["suppressed"])
        self.assertTrue(t_term["outcome_suppressed"])
        self.assertEqual(t_term["total"], 20)
        self.assertIsNone(t_term["active"])
        self.assertIsNone(t_term["terminated"])
        self.assertIsNone(t_term["share"])
        self.assertTrue(analytics.status_pie(small_term)["suppressed"])

        # >= 10 total, but active < 10 -> suppress both active & terminated
        small_act = pd.DataFrame({"AttritionFlag": [0, 0, 0] + [1] * 17})
        t_act = analytics.totals(small_act)
        self.assertFalse(t_act["suppressed"])
        self.assertTrue(t_act["outcome_suppressed"])
        self.assertEqual(t_act["total"], 20)
        self.assertIsNone(t_act["active"])
        self.assertIsNone(t_act["terminated"])
        self.assertIsNone(t_act["share"])

    def test_secondary_suppression_prevents_subtraction_leak(self):
        import pandas as pd

        # Group A has 2 terminated (primary suppressed), B and C are safe;
        # secondary suppression must also suppress one more group so A cannot be recovered.
        rows = (
            [("A", 1)] * 2 + [("A", 0)] * 20
            + [("B", 1)] * 12 + [("B", 0)] * 20
            + [("C", 1)] * 25 + [("C", 0)] * 30
        )
        frame = pd.DataFrame(rows, columns=["DepartmentName", "AttritionFlag"])
        chart = analytics.breakdown(frame, "DepartmentName")
        unsuppressed = [r for r in chart["rows"] if not r["outcome_suppressed"]]
        suppressed = [r for r in chart["rows"] if r["outcome_suppressed"]]
        self.assertGreaterEqual(len(suppressed), 2)
        for r in unsuppressed:
            self.assertGreaterEqual(r["terminated"], analytics.MIN_GROUP)
            self.assertGreaterEqual(r["active"], analytics.MIN_GROUP)
        for r in suppressed:
            self.assertIsNone(r["terminated"])
            self.assertIsNone(r["active"])
            self.assertIsNone(r["share"])

        # Single small total group (<10) triggers secondary count suppression.
        rows_count = (
            [("Small", 0)] * 5
            + [("Med", 0)] * 15 + [("Med", 1)] * 15
            + [("Big", 0)] * 20 + [("Big", 1)] * 20
        )
        count_chart = analytics.breakdown(pd.DataFrame(rows_count, columns=["DepartmentName", "AttritionFlag"]),
                                          "DepartmentName")
        self.assertEqual(count_chart["hidden"], 2)
        self.assertEqual([r["label"] for r in count_chart["rows"]], ["Big"])

    def test_zero_terminated_residual_triggers_secondary_suppression(self):
        import pandas as pd

        # Exact reproduction:
        # A: 20 active, 0 terminated; B: 20 active, 0 terminated; C: 20 active, 20 terminated
        # Aggregate: 80 total, 60 active, 20 terminated
        rows = (
            [("A", 0)] * 20
            + [("B", 0)] * 20
            + [("C", 0)] * 20 + [("C", 1)] * 20
        )
        frame = pd.DataFrame(rows, columns=["DepartmentName", "AttritionFlag"])
        t = analytics.totals(frame)
        self.assertEqual((t["total"], t["active"], t["terminated"]), (80, 60, 20))
        chart = analytics.breakdown(frame, "DepartmentName")
        by_label = {r["label"]: r for r in chart["rows"]}
        for label in ("A", "B", "C"):
            self.assertTrue(by_label[label]["outcome_suppressed"], label)
            self.assertIsNone(by_label[label]["active"], label)
            self.assertIsNone(by_label[label]["terminated"], label)
            self.assertIsNone(by_label[label]["share"], label)

    def test_zero_active_residual_triggers_secondary_suppression(self):
        import pandas as pd

        # Equivalent zero active residual:
        # A: 0 active, 20 terminated; B: 0 active, 20 terminated; C: 20 active, 20 terminated
        # Aggregate: 80 total, 20 active, 60 terminated
        rows = (
            [("A", 1)] * 20
            + [("B", 1)] * 20
            + [("C", 0)] * 20 + [("C", 1)] * 20
        )
        frame = pd.DataFrame(rows, columns=["DepartmentName", "AttritionFlag"])
        t = analytics.totals(frame)
        self.assertEqual((t["total"], t["active"], t["terminated"]), (80, 20, 60))
        chart = analytics.breakdown(frame, "DepartmentName")
        by_label = {r["label"]: r for r in chart["rows"]}
        for label in ("A", "B", "C"):
            self.assertTrue(by_label[label]["outcome_suppressed"], label)
            self.assertIsNone(by_label[label]["active"], label)
            self.assertIsNone(by_label[label]["terminated"], label)
            self.assertIsNone(by_label[label]["share"], label)

    def test_workforce_dimensions_never_expose_counts_below_min_group(self):
        frames = [
            analytics.workforce(),
            analytics.filtered({"DepartmentName": "Legal"}),
            analytics.filtered({"DepartmentName": "HR", "RemoteStatus": "Remote"}),
        ]
        for frame in frames:
            for col in analytics.DIMENSIONS:
                chart = analytics.breakdown(frame, col)
                for r in chart["rows"]:
                    self.assertGreaterEqual(r["count"], analytics.MIN_GROUP)
                    if r["outcome_suppressed"]:
                        self.assertIsNone(r["active"])
                        self.assertIsNone(r["terminated"])
                        self.assertIsNone(r["share"])
                    else:
                        self.assertGreaterEqual(r["active"], analytics.MIN_GROUP)
                        self.assertGreaterEqual(r["terminated"], analytics.MIN_GROUP)
                for p in (analytics.composition_pie(frame, col), analytics.terminations_pie(frame, col)):
                    for s in p["slices"]:
                        self.assertGreaterEqual(s["count"], analytics.MIN_GROUP)

    def test_filtered_workforce_page_hides_small_terminated_counts(self):
        page = self.client.get("/workforce?DepartmentName=Legal&dimension=RemoteStatus").get_data(as_text=True)
        self.assertIn("Suppressed", page)

    def test_score_histogram_merges_small_bins_and_preserves_contract(self):
        h = analytics.score_histogram()
        self.assertEqual(h["total"], 2000)
        self.assertEqual(sum(r["count"] for r in h["rows"]), h["total"])
        self.assertTrue(h["rows"])
        self.assertTrue(all(r["count"] >= analytics.MIN_GROUP for r in h["rows"]))
        # Complete score range preserved and bins contiguous.
        self.assertAlmostEqual(h["rows"][0]["from"], h["low"])
        self.assertAlmostEqual(h["rows"][-1]["to"], h["high"])
        for a, b in zip(h["rows"], h["rows"][1:]):
            self.assertAlmostEqual(a["to"], b["from"])
        # Threshold marker remains positioned at 0.10 on [0.03, 0.16].
        self.assertAlmostEqual(h["threshold"], 0.10)
        self.assertAlmostEqual(h["threshold_pct"], (0.10 - 0.03) / (0.16 - 0.03) * 100)
        self.assertEqual(h["max"], max(r["count"] for r in h["rows"]))

    def test_score_histogram_includes_boundary_scores(self):
        import pandas as pd

        scores = [0.03] * 10 + [0.16] * 10
        frame = pd.DataFrame({
            "PredictedAttritionProbability": scores,
            "PredictedClass": [0] * 10 + [1] * 10,
            "ClassificationThreshold": [0.10] * 20,
            "ActualAttritionFlag": [0] * 20,
        })
        h = analytics.score_histogram(frame=frame)
        self.assertEqual(h["total"], 20)
        self.assertEqual(sum(r["count"] for r in h["rows"]), 20)
        self.assertTrue(all(r["count"] >= analytics.MIN_GROUP for r in h["rows"]))
        self.assertAlmostEqual(h["rows"][0]["from"], 0.03)
        self.assertAlmostEqual(h["rows"][-1]["to"], 0.16)

    def test_score_histogram_small_and_empty_inputs_safe(self):
        import pandas as pd

        empty = pd.DataFrame(columns=[
            "PredictedAttritionProbability", "PredictedClass",
            "ClassificationThreshold", "ActualAttritionFlag",
        ])
        h_empty = analytics.score_histogram(frame=empty)
        self.assertEqual(h_empty["rows"], [])
        self.assertEqual(h_empty["total"], 0)
        self.assertEqual(h_empty["max"], 0)
        self.assertAlmostEqual(h_empty["threshold"], 0.10)

        tiny = pd.DataFrame({
            "PredictedAttritionProbability": [0.05, 0.06, 0.11, 0.12, 0.13],
            "PredictedClass": [0, 0, 1, 1, 1],
            "ClassificationThreshold": [0.10] * 5,
            "ActualAttritionFlag": [0] * 5,
        })
        h_tiny = analytics.score_histogram(frame=tiny)
        self.assertEqual(h_tiny["rows"], [])
        self.assertEqual(h_tiny["total"], 5)
        self.assertEqual(h_tiny["max"], 0)

    def test_pie_slices_add_up(self):
        frame = analytics.workforce()
        self.assertEqual(analytics.status_pie(frame)["total"], 10000)
        chart = analytics.terminations_pie(frame, "DepartmentName")
        # All visible slices must be >= MIN_GROUP; suppressed departments are excluded.
        self.assertTrue(all(s["count"] >= analytics.MIN_GROUP for s in chart["slices"]))
        self.assertEqual(sum(s["count"] for s in chart["slices"]), chart["total"])
        self.assertLessEqual(chart["total"], 913)
        self.assertLessEqual(len(chart["slices"]), 6)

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
