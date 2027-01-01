# Employee Attrition Analysis — Reusable Backend

This package exposes the existing fitted model and Stage 1–4 analysis functions to another Python application. The notebook remains the primary analytical record. This package does not provide HTTP endpoints, a dashboard or a new model.

For project overview, model evaluation results, and full dashboard setup instructions, see the [root README](../README.md).

## Architecture

| Module | Responsibility |
| --- | --- |
| `prediction.py` | Validates model inputs, validates/loads the trusted joblib bundle, performs single and batch predictions. |
| `explainability.py` | Computes an approximate interventional Shapley explanation in positive-class score space using a training-only background. |
| `recommendations.py` | Optional `google-genai` integration, model availability lookup and validation against Python's ML assessment. |
| `interventions.py` | Maps recommendations to the Stage 3 library and tracks human approval/progress in process memory. |
| `scenario_analysis.py` | Validated what-if scenarios, scenario comparison and one-feature sensitivity. |
| `schemas.py` | JSON-safe `{success, data, error, metadata}` response helpers. |
| `config.py` | Artifact paths, record scope and rejected-field policy. |
| `artifacts/` | Versioned fitted pipeline, metadata/checksum and anonymous notebook parity fixtures. |

## Install and artifact setup

Use the Python interpreter and packages listed in the root `requirements.txt`. The current artifact was exported with Python 3.14.2, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.3.5 and pandas 3.0.3. `load_model()` requires Python major version 3 and the same scikit-learn major/minor version as the artifact. The artifact metadata records all versions.

```powershell
python -m pip install -r requirements.txt
```

The checked-in project artifact is under `backend/artifacts/`. To regenerate it from the notebook's selected fitted model, execute the full notebook `notebook/Employee_Attrition_Analysis.ipynb`. Its final export cell saves the fitted estimator; normal backend requests never fit or tune a model. The artifact contains the fitted preprocessing/model pipeline, selected raw features, validation-selected threshold, positive class, constraints and 16-row training-only explanation background. The accompanying JSON contains the SHA-256 checksum and compatibility metadata. The parity fixture contains 24 anonymous held-out synthetic examples without outcomes.

`joblib` uses pickle-based serialization. Load only the trusted artifact from this project. A missing or incompatible artifact is reported by API functions as `MISSING_ARTIFACT` or `INCOMPATIBLE_ARTIFACT`; direct `load_model()` calls raise a descriptive `ArtifactError` subtype.

```python
from backend import load_model

bundle = load_model()
print(bundle.metadata["model_version"], bundle.features, bundle.threshold)
```

## Inputs and response format

Each prediction record is one JSON-compatible object containing exactly the 12 model input fields:

`DepartmentName`, `FunctionGroup`, `JobTitle`, `JobLevel`, `Exempt`, `LocationName`, `State`, `Region`, `WorkerType`, `EmploymentType`, `FTE`, and `RemoteStatus`.

Read `backend/artifacts/model_metadata.json` for field names and `Scenario_Input_Constraints.json` for the accepted categories/bounds. Missing values, extra fields, target/outcome columns, identifiers and sensitive attributes are rejected. Numeric/categorical values must satisfy artifact constraints; inputs are not silently clipped. The backend accepts anonymous model inputs and does not require or return names, employee numbers, contact details or sensitive fields.

Functions return a response envelope:

```json
{"success": true, "data": {}, "error": null, "metadata": {"model_version": "employee-attrition-gb-1.0.0"}}
```

Failures use `success: false`, `data: null` (or partial batch data), an `error` object with a stable `code` and human-readable `message`, and `metadata`. Common codes are `INVALID_INPUT`, `MISSING_ARTIFACT`, `INCOMPATIBLE_ARTIFACT`, `PREDICTION_FAILED`, `SERVICE_UNAVAILABLE` and `NOT_FOUND`.

## Single and batch predictions

```python
import json
from pathlib import Path
from backend import predict_employee, predict_multiple_employees

fixture_path = Path("backend/artifacts/notebook_prediction_fixtures.json")
employee = json.loads(fixture_path.read_text(encoding="utf-8"))["records"][0]["employee_data"]

one = predict_employee(employee)
many = predict_multiple_employees([employee, employee])
print(one["data"]["attrition_score"], one["data"]["classification"])
```

Batch responses preserve order and include an individual success/error envelope for each record. The model's positive class is `AttritionFlag = 1` and its existing threshold is stored in the artifact. Predictions are synthetic retrospective model assessments, not verified forecasts for current employees; performance is modest.

## Explanations and unified analysis

```python
from backend import explain_employee, analyze_employee

explanation = explain_employee(employee)
analysis = analyze_employee(employee, include_explanation=True, include_recommendations=False)
```

The explanation estimates interventional Shapley contributions for the positive-class model score. Contributions explain the fitted model only; they do not establish causes, intent or a real-world effect. The unified result keeps ML assessment authoritative and marks human review required.

## Gemini recommendations

Gemini is optional. Set `GEMINI_API_KEY` in the process environment and, optionally, set `GEMINI_MODEL` to a model that appears in the SDK model list. The function lists available models before calling one. Never place an API key in this repository or notebook.

```python
from backend import generate_recommendations, analyze_employee

# Set GEMINI_API_KEY in a secure environment/secret store before this call.
recommendation = generate_recommendations(employee)
analysis = analyze_employee(employee, include_recommendations=True)
```

If credentials or the SDK are unavailable, the recommendation call returns `SERVICE_UNAVAILABLE`; model prediction and explanations remain available. No mocked recommendation is generated by this backend. Only a successful SDK API call is marked `genuine_gemini_output: true`. Recommendations require human review and cannot change the Python-computed score, class or threshold.

## Retention interventions

```python
from backend import create_retention_plan, update_retention_plan, get_retention_plan

plan_result = create_retention_plan(recommendation["data"]["recommendation"])
plan = plan_result["data"]
intervention = plan["proposed_interventions"][0]
update_retention_plan(plan["plan_id"], intervention["intervention_id"], "Pending Approval")
update_retention_plan(plan["plan_id"], intervention["intervention_id"], "Approved", approved_by="HR reviewer")
current = get_retention_plan(plan["plan_id"])
```

New items start Proposed. Approval requires a named human reviewer and an explicit status transition. Plans are currently process-local in-memory objects and do not persist across restarts. Interventions are voluntary options, not proven retention strategies. Outcome tracking is descriptive and does not infer causal success.

## What-if analysis

```python
from backend import run_scenario, compare_scenarios, analyze_sensitivity

scenario = run_scenario(employee, {"JobLevel": 2})
comparison = compare_scenarios(employee, [
    {"scenario_name": "baseline-like", "changes": {}},
    {"scenario_name": "job-level input change", "changes": {"JobLevel": 2}},
])
sensitivity = analyze_sensitivity(employee, "JobLevel", [1, 2, 3])
```

Candidate values are checked against the artifact's constraints. Invalid entries are returned with errors without stopping other comparison scenarios. **A hypothetical change in model inputs is not evidence that making that real-world change would cause attrition risk to decrease.** A lower model score is not necessarily the best HR decision.

## Privacy and limitations

- The dataset is synthetic; predictions concern retrospective records and are not verified current-employee forecasts.
- Model performance is modest and probability scores are not calibrated in the saved model.
- Explanations are approximate and do not establish causation.
- AI recommendations require human review; the backend does not make employment decisions.
- Interventions are not proven retention strategies.
- What-if scenarios measure model sensitivity, not causal effects.
- Model predictions must never be used alone for employment decisions.
- Artifacts and fixtures contain only approved model features and anonymous retrospective examples, not actual outcome fields.

## Tests

The suite uses Python's standard library `unittest` and makes no Gemini calls:

```powershell
python -m unittest discover -s backend/tests -v
```

Tests check artifact integrity/loading in a fresh process, all 24 notebook parity fixtures, batch/single predictions, input rejection, threshold/class consistency, no model fitting, explanations, mocked recommendation validation, unavailable Gemini behavior, interventions, scenarios and JSON serialization.
