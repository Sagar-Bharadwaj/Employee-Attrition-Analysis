# Dashboard Integration Guide

This handoff lets a separate dashboard application call the Python backend without importing or executing the Jupyter notebook. It is framework-neutral and defines no HTTP endpoints. All backend functions listed here are synchronous Python calls.

## 1. Set up the Python environment

From the project root, create/use a virtual environment and install the declared packages:

```powershell
python -m pip install -r requirements.txt
```

Run the backend in the application process or in a Python service owned by the dashboard team. The current model artifact requires Python major version 3 and scikit-learn 1.9.x; see `backend/artifacts/model_metadata.json` for the artifact's exact versions.

## 2. Load backend and model artifacts

```python
from backend import load_model

model_bundle = load_model()
print(model_bundle.metadata["model_version"], model_bundle.threshold)
```

The call reads `backend/artifacts/attrition_model_v1.joblib` and validates it against `model_metadata.json`. It does not retrain. Missing and incompatible files raise `ArtifactError` / `ArtifactCompatibilityError`; API-ready prediction functions instead return `MISSING_ARTIFACT` / `INCOMPATIBLE_ARTIFACT`.

## 3. Submit an employee input and display assessment

The record must contain all 12 approved model features, with no IDs, targets, outcomes or sensitive fields. This example loads an anonymous synthetic fixture:

```python
import json
from pathlib import Path
from backend import predict_employee, predict_multiple_employees

fixture = json.loads(Path("backend/artifacts/notebook_prediction_fixtures.json").read_text())
employee = fixture["records"][0]["employee_data"]
one = predict_employee(employee, model_bundle)
batch = predict_multiple_employees([employee, fixture["records"][1]["employee_data"]], model_bundle)
if one["success"]:
    assessment = one["data"]
    # Render score, classification, threshold and record_scope with its limitations.
else:
    # Handle one["error"]["code"] and one["error"]["message"].
```

`attrition_score` is a model score for `AttritionFlag = 1`, not certainty or a calibrated prospective probability. Classification uses the stored 0.10 threshold. Batch rows are individually validated and their input order is preserved.

## 4. Retrieve and display explanations

```python
from backend import explain_employee, get_global_feature_importance

local = explain_employee(employee, model_bundle)
global_importance = get_global_feature_importance()
```

Show local feature contributions as model behavior, not causes. The global result reads the existing Stage 1 held-out permutation importance export. If its file is missing, handle `MISSING_ARTIFACT` rather than running the notebook in the dashboard process.

## 5. Request AI recommendations

Recommendation generation is synchronous and may wait on a network request. It is the only core operation that requires Gemini credentials. Configure `GEMINI_API_KEY` in the backend process's secure environment (and optionally `GEMINI_MODEL`). Never return or log the key.

```python
from backend import generate_recommendations

recommendations = generate_recommendations(employee, model_bundle)
if recommendations["success"]:
    result = recommendations["data"]
    # Show result["recommendation"] and its human_review_required flag.
    # Only result["genuine_gemini_output"] == True indicates an actual validated API response.
else:
    # SERVICE_UNAVAILABLE is expected when credentials, SDK, model access or quota are unavailable.
    # Keep the prediction and explanation visible; do not fabricate AI content.
```

`analyze_employee(employee, include_explanation=True, include_recommendations=True)` also combines these operations. Recommendation failure is returned inside `data.recommendations`; the ML model assessment remains authoritative.

## 6. Create and track a retention intervention plan

Only pass a recommendation that has the Stage 2 response fields and `human_review_required: true`. Plans start Proposed. The example `hr_recommendation.json` is an actual no-credentials error response; a dashboard should not pass that error envelope to plan creation.

```python
from backend import (create_retention_plan, update_retention_plan,
                     record_retention_outcome, get_retention_plan, get_retention_summary)

# `recommendation_data` is recommendations["data"]["recommendation"] after successful generation.
created = create_retention_plan(recommendation_data)
plan = created["data"]
item = plan["proposed_interventions"][0]
update_retention_plan(plan["plan_id"], item["intervention_id"], "Pending Approval")
approved = update_retention_plan(plan["plan_id"], item["intervention_id"], "Approved", approved_by="HR reviewer")
update_retention_plan(plan["plan_id"], item["intervention_id"], "In Progress")
record_retention_outcome(plan["plan_id"], item["intervention_id"], {
    "employee_participation": "Participated",
    "hr_observations": "Record only observations that were actually supplied.",
})
current = get_retention_plan(plan["plan_id"])
summary = get_retention_summary(plan["plan_id"])
```

Do not mark items approved without an explicit human reviewer. Outcome fields are not automatic. Plans are currently in-process memory and do not persist across restarts; a future application must provide its own approved storage layer if durable tracking is required.

## 7. Run what-if scenarios

```python
from backend import run_scenario, compare_scenarios, analyze_sensitivity

single = run_scenario(employee, {"JobLevel": 2}, model_bundle)
comparison = compare_scenarios(employee, [
    {"scenario_name": "No change", "changes": {}},
    {"scenario_name": "Hypothetical JobLevel input", "changes": {"JobLevel": 2}},
    {"scenario_name": "Invalid input example", "changes": {"Age": 40}},
], model_bundle)
sensitivity = analyze_sensitivity(employee, "JobLevel", [1, 2, 3], model_bundle)
```

Invalid scenarios are returned as individual error envelopes so valid comparison rows remain usable. Candidate values must follow the model constraints. **A hypothetical change in model inputs is not evidence that making that real-world change would cause attrition risk to decrease.** Do not label the lowest model score the best HR choice.

## 8. Handle invalid input and errors

Inspect `success` before reading `data`. On failure, display or map the stable `error.code`; do not infer behavior from message text. Common codes are documented in [`BACKEND_FRONTEND_CONTRACT.md`](BACKEND_FRONTEND_CONTRACT.md). For batches, inspect each `data.records[i]` envelope as well as the top-level envelope.

Null values are not accepted for model inputs. Required features are all mandatory. Unknown, target, outcome, identifier and sensitive fields are rejected. Do not remove an error and retry with clipped, defaulted or invented feature values.

## 9. Handle Gemini unavailable

When credentials are missing, `generate_recommendations` returns `success: false` and `SERVICE_UNAVAILABLE`. Core prediction and explanation do not require Gemini. Display the ML result and the service-unavailable state separately. Never label a fixture/mock as genuine Gemini output.

## Synchronous operation summary

| Operation | Synchronous | Gemini credentials required |
| --- | --- | --- |
| Load model / prediction / batch | Yes | No |
| Individual/global explanation | Yes | No |
| HR recommendations | Yes; includes network call | Yes for actual output |
| Intervention plan/status/outcome/summary | Yes | No |
| Scenario/comparison/sensitivity | Yes | No |

All outputs retain the synthetic/retrospective limitation. Model explanations do not establish causes, interventions are not proven retention strategies, hypothetical scenarios are not causal effects, and model output must never be used alone for employment decisions.
