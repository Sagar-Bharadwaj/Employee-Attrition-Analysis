# Employee Attrition Analysis

An academic HR analytics and machine-learning project built on a synthetic dataset of **10,000 employee records and 95 original columns**. The repository combines exploratory data analysis, a serialized Gradient Boosting classification backend (Stages 1–5), a framework-neutral integration package, and a local Flask dashboard.

> **Important scope notice:** The dataset is **synthetic and cross-sectional**. Model scores are **retrospective classifications** (not validated future attrition forecasts). Feature importances, explanations, and what-if scenarios describe fitted-model behavior — they do not establish causation. Outputs must never be used alone for employment decisions.

## Dataset

- Source dataset repository: https://github.com/Ayeohkayy/synthetic-hr-analytics-database
- Processed file used by the dashboard: `data/Employee_Attrition_Analysis_Ready.csv` (9,087 active, 913 terminated; target `AttritionFlag`: `0` = Active, `1` = Terminated).
- All analytics use explicit non-sensitive column whitelists; model inputs exclude identifiers, targets, outcomes, and sensitive demographic attributes.

## Repository Structure

```text
employee-attrition-analysis/
├── backend/
│   ├── artifacts/
│   │   ├── attrition_model_v1.joblib
│   │   ├── model_metadata.json
│   │   └── notebook_prediction_fixtures.json
│   ├── config.py
│   ├── explainability.py
│   ├── interventions.py
│   ├── prediction.py
│   ├── recommendations.py
│   ├── scenario_analysis.py
│   ├── schemas.py
│   ├── tests/test_backend.py
│   └── README.md
├── dashboard/
│   ├── app.py                  # Flask server (8 routes)
│   ├── service.py              # Thin adapter over backend/
│   ├── analytics.py            # Aggregate-only workforce analytics
│   ├── templates/              # Jinja2 templates (pure HTML/CSS/SVG charts)
│   ├── static/                 # CSS and vanilla JS
│   ├── tests/test_dashboard.py
│   ├── requirements.txt
│   └── README.md
├── data/
│   ├── model_explainability/
│   ├── hr_recommendations/
│   ├── retention_interventions/
│   └── what_if_analysis/
├── integration/
│   ├── documentation/          # Contracts, guide, backend_functions.json
│   ├── examples/               # Anonymous example envelopes
│   ├── schemas/                # JSON Schema Draft 2020-12 definitions
│   └── tests/test_integration.py
├── notebook/
│   └── Employee_Attrition_Analysis.ipynb
├── README.md
└── requirements.txt
```

## Model & Backend Capabilities

The consolidated notebook `notebook/Employee_Attrition_Analysis.ipynb` preserves the exploratory analysis and produces the fitted model exported to `backend/artifacts/attrition_model_v1.joblib`:

- **Algorithm:** Gradient Boosting classifier (with fitted preprocessing pipeline), uncalibrated.
- **Classification threshold:** `0.10` (`positive_class = 1`).
- **Approved inputs (12):** `DepartmentName`, `FunctionGroup`, `JobTitle`, `JobLevel`, `Exempt`, `LocationName`, `State`, `Region`, `WorkerType`, `EmploymentType`, `FTE`, and `RemoteStatus`.
- **Stage 1 (Explainability):** Held-out global permutation importance and approximate interventional Shapley contributions (`explain_employee`, `get_global_feature_importance`).
- **Stage 2 (AI Recommendations):** Optional Google Gemini integration via `google-genai` and `GEMINI_API_KEY`. Without credentials or SDK, returns `SERVICE_UNAVAILABLE` and never fabricates AI text.
- **Stage 3 (Retention Interventions):** Maps validated recommendations to voluntary intervention options with explicit human-approval transitions (`Proposed` → `Pending Approval` → `Approved` → `In Progress` → `Completed`). Stored in process memory only (not durable).
- **Stage 4 (What-If Analysis):** Validated hypothetical input comparisons and one-feature sensitivity (`run_scenario`, `compare_scenarios`, `analyze_sensitivity`).
- **Stage 5 (Reusable Interface):** Synchronous Python functions in `backend/` returning `{success, data, error, metadata}` envelopes. No HTTP endpoints exist inside `backend/`. See [`backend/README.md`](backend/README.md) and [`integration/documentation/DASHBOARD_INTEGRATION_GUIDE.md`](integration/documentation/DASHBOARD_INTEGRATION_GUIDE.md).

## Compatibility & Installation

The checked-in model artifact was exported with **Python 3.14.2**, **scikit-learn 1.9.1**, **joblib 1.6.0**, **numpy 2.3.5**, **pandas 3.0.3**, and requires **pyarrow 24.0.0** for deserialization. Keep these versions aligned with `backend/artifacts/model_metadata.json`.

Install core backend dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

To run the local Flask dashboard as well:

```bash
python -m pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Then open `http://127.0.0.1:5000`.

### Optional environment variables (dashboard)

- `GEMINI_API_KEY` — optional; enables live Gemini recommendations. Core ML prediction, explanations, and what-if analysis work without it.
- `GEMINI_MODEL` — optional; explicitly select an available Gemini model name.
- `DASHBOARD_SECRET_KEY` — recommended for stable sessions across restarts (defaults to an ephemeral random key).
- `DASHBOARD_COOKIE_SECURE` — set to `true` when served over HTTPS (default `false` for local HTTP).
- `DASHBOARD_COOKIE_SAMESITE` — cookie `SameSite` policy (default `Lax`).
- `PORT` — local listening port (default `5000`).

## Running Tests

From the project root:

```bash
python -m unittest discover -s backend/tests -v
python -m unittest discover -s integration/tests -v
python -m unittest discover -s dashboard/tests -v
```

## Known Limitations

- The dataset is synthetic and cross-sectional; scores are retrospective assessments, not verified future forecasts.
- Predictive performance is modest and scores are uncalibrated.
- Explanations and feature importances do not establish causation.
- What-if changes measure model sensitivity, not causal effects of real-world HR actions.
- Optional Gemini recommendations require `google-genai`, `GEMINI_API_KEY`, and human review.
- Dashboard sessions and retention plans are **process-local in-memory stores** suitable for local demos only — they are lost on restart and not shared across workers.
- Authentication, authorization, a production WSGI server, HTTPS, and durable database storage are required before any non-local deployment.
- Outputs must never be used alone for employment decisions.
