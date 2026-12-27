# JSON Schema Index

All schemas use JSON Schema Draft 2020-12. Model-field enums and ranges follow the serialized backend artifact's training-derived input constraints.

| Schema | Validates |
| --- | --- |
| `employee_prediction_input.schema.json` | One exact 12-feature anonymous model input |
| `batch_prediction_input.schema.json` | Non-empty array of employee input records |
| `prediction_response.schema.json` | Single prediction response envelope |
| `batch_prediction_response.schema.json` | Batch response with per-record envelopes |
| `explainability_response.schema.json` | Individual local model explanation envelope |
| `global_feature_importance_response.schema.json` | Stage 1 global importance response |
| `hr_recommendation_response.schema.json` | Successful validated Gemini response or unavailable-service response |
| `retention_intervention_plan.schema.json` | Proposed/trackable plan response |
| `intervention_tracking_update.schema.json` | Status transition request; approval requires `approved_by` |
| `intervention_tracking_update_response.schema.json` | Status update response envelope |
| `intervention_outcome_input.schema.json` | Explicitly recorded outcome request |
| `retention_summary_response.schema.json` | Per-plan process summary envelope |
| `what_if_scenario_input.schema.json` | `{employee_data, changes}` scenario request |
| `what_if_scenario_response.schema.json` | Single hypothetical scenario response |
| `scenario_comparison_response.schema.json` | Comparison response with individual result/error entries |
| `error_response.schema.json` | Standard `{success:false,data,error,metadata}` error envelope |

Example-to-schema mappings are asserted by `integration/tests/test_integration.py`. The `hr_recommendation.json` example is an actual `SERVICE_UNAVAILABLE` response from the no-credentials environment. It is not a mocked recommendation presented as Gemini output.
