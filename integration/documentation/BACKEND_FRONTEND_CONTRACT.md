# Backend ↔ Frontend Contract

This contract describes the synchronous Python package only. It defines no HTTP routes. Function names and module locations are mirrored in [`backend_functions.json`](backend_functions.json), which is checked by integration tests.

## Input record

`employee_data` is a JSON object with exactly these 12 required, non-null model inputs. No employee ID is accepted by the scoring functions. Categories and numeric ranges must also match [`../schemas/employee_prediction_input.schema.json`](../schemas/employee_prediction_input.schema.json) and the model's training-derived constraints.

| Field | JSON type | Requirement |
| --- | --- | --- |
| `DepartmentName` | string | Observed training category |
| `FunctionGroup` | string | Observed training category |
| `JobTitle` | string | Observed training category |
| `JobLevel` | integer | One of the observed training levels; 1–10 range |
| `Exempt` | boolean | `true` or `false` |
| `LocationName` | string | Observed training category |
| `State` | string | Observed training category |
| `Region` | string | Observed training category |
| `WorkerType` | string | Observed training category |
| `EmploymentType` | string | Observed training category |
| `FTE` | number | Inclusive training-derived range intersected with 0–1 |
| `RemoteStatus` | string | Observed training category |

The exact category enums and numeric bounds are in `data/what_if_analysis/Scenario_Input_Constraints.json` and in the validation constraints bundled with the model. Extra fields are rejected, including target, outcomes, identifiers and sensitive attributes. Missing values and JSON `null` are rejected. Values are never silently clipped.

Batch input is a non-empty JSON array of employee input objects. Each row is validated independently.

## Response envelope and errors

All callable business functions return:

```json
{"success": true, "data": {}, "error": null, "metadata": {}}
```

or:

```json
{"success": false, "data": null, "error": {"code": "INVALID_INPUT", "message": "..."}, "metadata": {}}
```

`load_model()` is the exception: it returns a `ModelBundle`, and raises `ArtifactError` / `ArtifactCompatibilityError` for missing or incompatible files. Functions map these to `MISSING_ARTIFACT` and `INCOMPATIBLE_ARTIFACT`.

| Error code | Meaning |
| --- | --- |
| `INVALID_INPUT` | Missing/extra/disallowed feature, invalid domain value, status or request shape |
| `MISSING_ARTIFACT` | Model or required importance export is missing |
| `INCOMPATIBLE_ARTIFACT` | Checksum, feature contract, package compatibility or serialized artifact is invalid |
| `PREDICTION_FAILED` | Existing estimator could not score a validated row |
| `SERVICE_UNAVAILABLE` | Gemini SDK/key/model/request unavailable; core prediction is separate |
| `NOT_FOUND` | In-memory plan/intervention is not present in this process |

No response includes an API key. The backend itself is synchronous; a UI should call it through its own application process/worker. Recommendation generation can take longer because it performs a Gemini network request.

## Function reference

All locations are importable Python modules. Unless noted, calls are synchronous and return the standard envelope.

| Function | Module | Required arguments | Optional arguments | Return / errors |
| --- | --- | --- | --- | --- |
| `load_model()` | `backend.prediction` | none | `artifact_dir: str \| Path \| None = None` | `ModelBundle`; raises missing/incompatible artifact exceptions |
| `predict_employee(employee_data)` | `backend.prediction` | `employee_data: dict` | `bundle: ModelBundle \| None = None` | prediction envelope; `INVALID_INPUT`, artifact errors, `PREDICTION_FAILED` |
| `predict_multiple_employees(employee_records)` | `backend.prediction` | `employee_records: list[dict]` | `bundle: ModelBundle \| None = None` | batch envelope with per-row success/error; `INVALID_INPUT`, artifact errors |
| `explain_employee(employee_data)` | `backend.explainability` | `employee_data: dict` | `bundle=None`, `permutations_per_reference: int = 4`, `seed: int = 2718` | explanation envelope; `INVALID_INPUT`, artifact errors |
| `get_global_feature_importance()` | `backend.explainability` | none | none | importance envelope; `MISSING_ARTIFACT`, `INCOMPATIBLE_ARTIFACT` |
| `generate_recommendations(employee_data)` | `backend.recommendations` | `employee_data: dict` | `bundle=None` | recommendation envelope; `INVALID_INPUT`, `SERVICE_UNAVAILABLE`, artifact error. Requires `GEMINI_API_KEY` for an actual call. |
| `create_retention_plan(recommendation)` | `backend.interventions` | `recommendation: dict` | none | plan envelope; `INVALID_INPUT` |
| `update_retention_plan(plan_id, intervention_id, status)` | `backend.interventions` | `plan_id: str`, `intervention_id: str`, `status: str` | `approved_by: str \| None = None` | updated intervention envelope; `INVALID_INPUT`, `NOT_FOUND` |
| `record_retention_outcome(plan_id, intervention_id, outcome)` | `backend.interventions` | two IDs and `outcome: dict` | none | updated intervention envelope; `INVALID_INPUT`, `NOT_FOUND` |
| `get_retention_plan(plan_id)` | `backend.interventions` | `plan_id: str` | none | plan envelope; `NOT_FOUND` |
| `get_retention_summary(plan_id)` | `backend.interventions` | `plan_id: str` | none | status counts and descriptive rates; `NOT_FOUND` |
| `run_scenario(employee_data, changes)` | `backend.scenario_analysis` | employee object and `changes: dict` | `bundle=None` | scenario envelope; `INVALID_INPUT`, artifact errors |
| `compare_scenarios(employee_data, scenarios)` | `backend.scenario_analysis` | employee object and list/name-map `scenarios` | `bundle=None` | comparison envelope; individual bad scenarios are represented as errors |
| `analyze_sensitivity(employee_data, feature, candidate_values)` | `backend.scenario_analysis` | employee object, feature string, candidate list | `bundle=None` | sensitivity envelope; `INVALID_INPUT`, artifact errors |
| `analyze_employee(employee_data)` | `backend` | `employee_data: dict` | `include_explanation: bool = True`, `include_recommendations: bool = False` | unified response; recommendation service failure does not replace the ML assessment |

More detailed descriptions and argument strings are also in `backend_functions.json`; example calls are in the integration guide. The package does not expose a separate intervention-summary function under any other name.

## Prediction response fields

`data.attrition_score` is the existing fitted pipeline's score for positive class 1 (`AttritionFlag = 1`). The model is uncalibrated; do not render this score as certainty or a calibrated real-world probability. `classification` is `1` iff score ≥ the stored threshold (`0.10`). `positive_class` is `1`. `record_scope` explicitly says synthetic retrospective data. `limitations` includes the modest performance and no-alone-use warning.

Batch `data.records` is ordered like the input array. Each entry has `record_index`, `success`, `data`, `error`, `metadata`. One invalid row does not prevent valid rows from being scored.

## Explainability fields

`data.contributions` contains `feature`, `observed_value`, and `model_contribution`. Contributions are approximate interventional Shapley values relative to the training-only background and are in positive-class score units. They are model contributions, not causal factors. Global importance returns `Rank`, `Feature`, `Mean PR-AUC decrease`, and `Repeat standard deviation`; it describes held-out predictive reliance, not causation.

## Recommendation fields and provenance

A successful Gemini response has `data.recommendation` with the Stage 2 fields: `employee_record_id`, `model_assessment`, `key_observations`, `areas_to_investigate`, `recommended_interventions`, `additional_information_needed`, `limitations`, and `human_review_required`. The envelope adds `generation_source`, `genuine_gemini_output`, `model_name`, and `record_scope`. A genuine response is marked true only after an actual Gemini SDK request succeeds and validates. With credentials absent, the actual backend returns `success: false`, `error.code: SERVICE_UNAVAILABLE`, `genuine_gemini_output: false`; it does not fabricate a recommendation.

## Intervention fields, dates and statuses

Plan dates are ISO 8601 calendar dates (`YYYY-MM-DD`); `plan_created_at` is UTC ISO 8601 datetime. New intervention status is `Proposed`. Permitted statuses are `Proposed`, `Pending Approval`, `Approved`, `In Progress`, `Completed`, `Declined`, and `Cancelled`. Approval requires moving through `Pending Approval` and providing `approved_by`. A plan is process-local memory and is lost when the Python process restarts.

Outcome fields may record participation, HR observations, notes, voluntary feedback/rating, observed changes, follow-up completion, and a separately sourced actual attrition outcome. They do not imply intervention causality. `get_retention_summary` returns status counts, approval/completion rates when denominators exist, and `causal_effectiveness_claim: false`.

## What-if fields and disclaimers

Scenario request convention in the integration guide is `{employee_data, changes}`; call `run_scenario(employee_data, changes)`. A response carries `baseline_assessment`, `scenario_assessment`, signed `score_difference`, absolute difference, percentage-point difference, classification-change flag, changed/unchanged features, and limitations. Scenario scores are hypothetical model sensitivity results.

The exact dashboard-facing notice is: **“A hypothetical change in model inputs is not evidence that making that real-world change would cause attrition risk to decrease.”** Proposed interventions are not approved interventions; a scenario score is not an actual outcome; model contributions do not show causes. None of these results should be used alone in employment decisions.
