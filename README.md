# Employee Attrition Analysis

An academic HR analytics and machine-learning project built on a synthetic dataset of **10,000 employee records and 95 original columns**. The repository combines exploratory data analysis, a serialized Gradient Boosting classification backend, a framework-neutral integration package, and a local Flask dashboard with small-group privacy suppression.

> **Important scope notice:** The dataset is synthetic and cross-sectional. Model scores are **retrospective classifications**, not validated forecasts of future attrition. Explanations, feature importances, and what-if scenarios describe fitted-model behavior and do not establish causation. Outputs must never be used alone to make employment decisions.

---

## Key Highlights

- **End-to-end academic workflow:** Exploratory data analysis, feature engineering, model evaluation, explainability, and what-if analysis consolidated in a single reproducible notebook.
- **Reusable Python backend:** Synchronous functions over a checksum-verified Gradient Boosting artifact (`employee-attrition-gb-1.0.0`) using a strict 12-feature input contract.
- **Privacy-aware Flask dashboard:** Server-rendered HTML/CSS/SVG interface requiring no external CDNs or internet connection, with primary and complementary small-group suppression (`< 10` records) across Workforce views and adaptive adjacent-bin merging for the Overview score histogram.
- **Zero-trust client cookies:** Employee assessment inputs are kept in process-local server-side memory rather than readable client-side signed cookies.
- **Verified offline test suites:** 55 automated unit and integration tests covering model parity, input rejection, JSON Schema contracts, privacy suppression, and dashboard routes.

---

## Problem Statement and Objectives

Understanding patterns associated with employee attrition helps HR teams identify questions worth investigating qualitatively. This project aims to:

1. Clean, explore, and summarize attrition patterns across departments, roles, tenure, locations, and work arrangements in a synthetic HR dataset.
2. Wrap a retrospective Gradient Boosting classifier in a validated, reusable Python backend without retraining at inference time.
3. Provide local and global model explanations plus hypothetical what-if sensitivity analysis with explicit non-causal framing.
4. Present workforce aggregates and model assessments through a clean, accessible, privacy-aware Flask dashboard.
5. Maintain strict input validation, human-review boundaries, and machine-readable backend/frontend contracts.

---

## System Architecture

```text
Browser
   │
   ▼
Flask Dashboard (dashboard/app.py)
   ├── analytics.py   ──► data/Employee_Attrition_Analysis_Ready.csv (non-sensitive aggregates)
   │                  ──► data/Employee_Attrition_Predictions.csv  (held-out evaluation)
   └── service.py     ──► backend/ (in-process synchronous Python calls; no REST API)
                             ├── prediction.py        ──► backend/artifacts/attrition_model_v1.joblib
                             ├── explainability.py    ──► data/model_explainability/
                             ├── scenario_analysis.py ──► data/what_if_analysis/
                             ├── recommendations.py   ──► optional Google Gemini API
                             └── interventions.py     ──► data/retention_interventions/
```

The backend exposes **Python functions**, not HTTP endpoints. The Flask application imports `backend` directly inside the same Python process.

---

## Project Structure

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
│   ├── app.py                              # Flask application and routes
│   ├── analytics.py                        # Aggregate analytics and small-group suppression
│   ├── service.py                          # Thin adapter over backend/
│   ├── templates/                          # Jinja2 HTML templates
│   ├── static/                             # CSS and vanilla JavaScript
│   ├── tests/test_dashboard.py
│   ├── DASHBOARD_ARCHITECTURE_PROPOSAL.md  # Superseded historical proposal
│   ├── requirements.txt
│   └── README.md
├── data/
│   ├── Employee_Attrition_Analysis_Dataset.csv
│   ├── Employee_Attrition_Cleaned.csv
│   ├── Employee_Attrition_Analysis_Ready.csv
│   ├── Employee_Attrition_Predictions.csv
│   ├── model_explainability/
│   ├── hr_recommendations/
│   ├── retention_interventions/
│   └── what_if_analysis/
├── integration/
│   ├── documentation/                      # Contracts, guide, backend_functions.json
│   ├── examples/                           # Anonymous synthetic response examples
│   ├── schemas/                            # JSON Schema Draft 2020-12 definitions
│   ├── tests/test_integration.py
│   └── README.md
├── notebook/
│   └── Employee_Attrition_Analysis.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Technology Stack

- **Language & runtime:** Python 3.14.2 (matches serialized model artifact)
- **Data & ML:** pandas 3.0.3, NumPy 2.3.5, scikit-learn 1.9.1, joblib 1.6.0, pyarrow 24.0.0
- **Visualization (notebook):** Matplotlib, Seaborn
- **Web dashboard:** Flask 3.x, Jinja2, HTML, CSS, inline SVG, vanilla JavaScript (no CDN required)
- **Validation & testing:** `jsonschema` (Draft 2020-12), Python standard library `unittest`
- **Optional AI integration:** `google-genai` SDK (requires `GEMINI_API_KEY`; not required for core ML features)

---

## Dataset Description

- **Source:** [Ayeohkayy/synthetic-hr-analytics-database](https://github.com/Ayeohkayy/synthetic-hr-analytics-database) (synthetic HR dataset used for academic analysis)
- **Size:** 10,000 employee records and 95 original columns
- **Target column:** `AttritionFlag`
  - `0` — Active (**9,087** records, 90.87%)
  - `1` — Terminated (**913** records, 9.13%)
- **Privacy policy:** Identifiers, targets, outcomes, and sensitive demographic attributes (such as `Age`, `Gender`, `Ethnicity`, `Email`, `EmployeeID`) are rejected by the backend prediction interface and excluded from dashboard analytics whitelists.

---

## Machine Learning Methodology

The modelling workflow in [`notebook/Employee_Attrition_Analysis.ipynb`](notebook/Employee_Attrition_Analysis.ipynb) exports its fitted pipeline to `backend/artifacts/attrition_model_v1.joblib`. Normal backend requests never retrain or tune the model.

- **Model:** Gradient Boosting classifier with fitted preprocessing pipeline (`probability_calibrated: false`)
- **Classification threshold:** `0.10` (`positive_class = 1`)
- **Approved prediction inputs (12):**

| Feature | Type | Description |
| --- | --- | --- |
| `DepartmentName` | categorical | Observed training department |
| `FunctionGroup` | categorical | Observed function group |
| `JobTitle` | categorical | Observed job title |
| `JobLevel` | integer | Observed whole-number job level (1–10 range) |
| `Exempt` | boolean | FLSA exempt indicator |
| `LocationName` | categorical | Observed work location |
| `State` | categorical | Observed state or `Remote` |
| `Region` | categorical | Observed geographic region |
| `WorkerType` | categorical | Observed worker type |
| `EmploymentType` | categorical | Observed employment type |
| `FTE` | number | Full-time equivalent (training-derived inclusive range 0.6–1.0) |
| `RemoteStatus` | categorical | Work arrangement (`Onsite`, `Hybrid`, `Remote`) |

Exact category enums and numeric bounds are stored in `data/what_if_analysis/Scenario_Input_Constraints.json` and inside the model bundle. Missing values, `null`, out-of-range values, extra columns, and rejected fields are never silently clipped or defaulted.

---

## Model Evaluation and Results

Evaluated on the **2,000-record held-out test set** (`data/Employee_Attrition_Predictions.csv`) at the stored **0.10** threshold:

| Metric | Value |
| --- | ---: |
| Accuracy | 62.4% |
| Precision | 13.6% |
| Recall | 58.5% |
| ROC-AUC | ~0.64 |
| PR-AUC | ~0.13 |

### Confusion Matrix (n = 2,000)

| | Predicted Active | Predicted Terminated |
| --- | ---: | ---: |
| **Actual Active** | 1,140 | 677 |
| **Actual Terminated** | 76 | 107 |

**Interpretation:** At the `0.10` threshold, the model flags 784 of 2,000 records (39.2%). Most flagged records (677 of 784, or 86.4%) are false positives, while 76 of 183 terminated records are missed. These modest metrics reflect the difficulty of retrospective classification from limited job/location attributes on synthetic cross-sectional data.

---

## Dashboard Functionality

The Flask dashboard provides **six visible navigation pages**:

| Page | Route | Description |
| --- | --- | --- |
| Overview | `/` | Aggregate KPIs, summary pie charts, group breakdowns, and an adaptive-bin held-out score histogram (every displayed bin represents at least 10 records) |
| Workforce | `/workforce` | Interactive filtering and dimension breakdowns with primary and complementary small-group suppression (`< 10` records) across counts, outcomes, percentages, tooltips, pie charts, and tables |
| Assessment | `/assessment` | Anonymous 12-feature input form (6 selected, 6 auto-derived from observed dataset links), model score vs. `0.10` threshold, and local interventional Shapley explanation |
| Feature Importance | `/importance` | Held-out global permutation importance chart and table (PR-AUC decrease) |
| What-if | `/whatif` | Hypothetical multi-scenario comparison and one-feature sensitivity analysis with non-causal notices |
| Methodology | `/methodology` | Model summary, test-set confusion matrix, evaluation metrics, and explicit limitations |

Two additional routes remain implemented in the codebase for backend completeness but are **intentionally hidden from the main navigation**: `/recommendations` (AI Recommendations) and `/plans` (Retention Plans). See [`dashboard/README.md`](dashboard/README.md) for details.

---

## Backend Functionality

The `backend/` package provides synchronous Python functions returning a consistent JSON-compatible envelope (`{"success": bool, "data": ..., "error": ..., "metadata": ...}`):

- **Prediction:** `load_model`, `predict_employee`, `predict_multiple_employees`
- **Explainability:** `explain_employee` (approximate interventional Shapley values), `get_global_feature_importance`
- **What-if analysis:** `run_scenario`, `compare_scenarios`, `analyze_sensitivity`
- **Optional AI recommendations:** `generate_recommendations` (requires `google-genai` and `GEMINI_API_KEY`; returns `SERVICE_UNAVAILABLE` otherwise and never fabricates AI output)
- **Retention interventions:** `create_retention_plan`, `update_retention_plan`, `record_retention_outcome`, `get_retention_plan`, `get_retention_summary` (process-local memory only; requires explicit human approval transitions)
- **Unified helper:** `analyze_employee`

See [`backend/README.md`](backend/README.md) and [`integration/documentation/BACKEND_FRONTEND_CONTRACT.md`](integration/documentation/BACKEND_FRONTEND_CONTRACT.md) for full contracts and error codes.

---

## Installation and Setup (Windows PowerShell)

Use Python **3.14.2** to match the serialized model artifact (`backend/artifacts/model_metadata.json`).

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install backend + dashboard dependencies (includes pinned model stack)
python -m pip install -r dashboard/requirements.txt
```

To install only the core backend dependencies without Flask:

```powershell
python -m pip install -r requirements.txt
```

---

## Running the Application

From the project root with your virtual environment activated:

```powershell
python dashboard/app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Configuration and Optional Gemini Integration

The core ML dashboard (Overview, Workforce, Assessment, Feature Importance, What-if, and Methodology) runs completely **without** a Gemini API key or `google-genai`.

Optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `5000` | Local HTTP port for the Flask server |
| `DASHBOARD_SECRET_KEY` | ephemeral random key | Fixed secret key for stable session cookies across restarts |
| `DASHBOARD_COOKIE_SECURE` | `false` | Set to `true` when serving over HTTPS |
| `DASHBOARD_COOKIE_SAMESITE` | `Lax` | Cookie `SameSite` policy |
| `GEMINI_API_KEY` | unset | Enables optional live Gemini calls on the retained `/recommendations` route |
| `GEMINI_MODEL` | unset | Explicitly select an available Gemini model name |

Never commit API keys or `.env` files to the repository.

---

## Python Backend Usage Example

```python
import json
from pathlib import Path
from backend import load_model, predict_employee, explain_employee, run_scenario

bundle = load_model()
fixture_path = Path("backend/artifacts/notebook_prediction_fixtures.json")
employee = json.loads(fixture_path.read_text(encoding="utf-8"))["records"][0]["employee_data"]

prediction = predict_employee(employee, bundle)
explanation = explain_employee(employee, bundle)
scenario = run_scenario(employee, {"JobLevel": 2}, bundle)

print(prediction["data"]["attrition_score"], prediction["data"]["classification"])
```

The backend is a local Python package interface, not a REST API.

---

## Testing Instructions

Run all three offline `unittest` suites from the project root:

```powershell
python -m unittest discover -s backend/tests -v
python -m unittest discover -s integration/tests -v
python -m unittest discover -s dashboard/tests -v
```

- `backend/tests` — 19 tests covering artifact loading in a fresh process, parity with all 24 notebook fixtures, input rejection, explanations, scenarios, interventions, and graceful no-Gemini handling.
- `integration/tests` — 11 tests validating all JSON Schemas, published examples, documented function signatures, privacy scans, and absence of HTTP endpoints inside `backend/`.
- `dashboard/tests` — 25 tests covering all routes, server-side session storage, CSRF protection, live backend prediction round-trip, small-group primary/secondary suppression (including zero residuals), adaptive histogram merging, and retention-plan workflows.

---

## Limitations and Responsible-Use Considerations

- **Synthetic data:** The dataset is synthetic and does not represent real employees or an actual organization.
- **Retrospective scope:** Scores reflect retrospective classification on cross-sectional data, not validated prospective attrition forecasting.
- **Uncalibrated scores:** Model scores are uncalibrated and modest in accuracy (see Evaluation Results); they should not be interpreted as reliable future probabilities.
- **Potential post-outcome attributes:** Some dataset fields may have been recorded after the attrition outcome.
- **Non-causal explanations:** Feature importance and local Shapley contributions describe fitted-model behavior, not real-world causes of turnover.
- **Non-causal what-if scenarios:** Hypothetical input changes measure model sensitivity only, not causal effects of HR interventions.
- **Unvalidated interventions:** Retention intervention options are not proven retention strategies.
- **Human decision-making required:** Model outputs, explanations, and scenarios must **never** be used alone to make employment decisions.
- **Local-demo storage:** Dashboard session state and retention plans are stored in process-local memory and are lost on restart. Authentication, HTTPS, a production WSGI server, and durable storage are required before any non-local deployment.

---

## Future Improvements

- Add authentication, role-based access control, and HTTPS deployment behind a production WSGI server (e.g., Gunicorn or Waitress).
- Replace process-local session and retention-plan stores with durable database-backed storage.
- Collect longitudinal, prospective data before attempting any real-world forecasting validation.
- Evaluate calibrated models and fairness metrics across relevant subgroups.
- Expose batch scoring (`predict_multiple_employees`) with privacy-safe upload handling and validation summaries.

---

## Contributors

- **Sagar Rangaswamy Bharadwaj** - 1WN25CS211
- **Samanth Melmane** - 1WN25CS214
- **Sanjana K Khavast** - 1WN25CS220
- **Shreyas S P** - 1WN25CS242
  
- Dataset source: [Ayeohkayy/synthetic-hr-analytics-database](https://github.com/Ayeohkayy/synthetic-hr-analytics-database).

*No license file is currently included in this repository.*
