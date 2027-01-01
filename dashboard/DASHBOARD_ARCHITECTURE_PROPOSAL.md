# Dashboard Stage 0: repository audit and architecture proposal

> **SUPERSEDED:** This proposal recommended Streamlit before implementation began. The actual dashboard implemented in `dashboard/` is a **server-rendered Flask application** (`dashboard/app.py`) with pure HTML/CSS/SVG charts and direct in-process `backend/` calls. This document is kept for historical context only. See [`dashboard/README.md`](README.md) for current run instructions.

Status: **superseded by Flask implementation**. Originally audited: `main` at commit `b888502`.

## 1. Blocker: the model does not load from a clean setup

`load_model()` fails with `INCOMPATIBLE_ARTIFACT` because the saved model needs `pyarrow`, which `requirements.txt` does not list.

- Integration tests: 11 run, 3 failures and 1 error, consistent with the model not loading.
- Backend tests: the module cannot be imported for the same reason.
- No live prediction or explanation has been verified in this audit.

**Proposed fix (backend owner's decision):** add `pyarrow` to `requirements.txt`, pinned to the version on the machine that exported the model (`pip show pyarrow`). The model does not need retraining or re-exporting.

The audit ran on Python 3.13.18 with pandas 3.0.5 and NumPy 2.5.3. The model was exported with Python 3.14.2, pandas 3.0.3 and NumPy 2.3.5, so tests should be repeated on the pinned versions.

## 2. Recommended architecture: Streamlit, in the same Python process

```text
Browser  ->  Streamlit app (dashboard/)  ->  backend package  ->  model artifact
                     |
                     +-> data/ CSV files (aggregates only)
```

| Option | For | Against |
| --- | --- | --- |
| **A. Streamlit (recommended)** | Imports the backend directly; no API contract or CORS; one deployment; Gemini key stays server-side | Less control over layout and accessibility |
| B. React + FastAPI | Full UI control; can scale the two parts separately | New route contract, two codebases, two deployments, authentication work |
| C. Flask with server-rendered pages | Same process, full HTML control; Flask was present in the audit environment | Forms, charts and states are all hand-built |

Choose B if a custom web frontend is a grading requirement or the app must serve real users.

### Proposed layout

```text
dashboard/
├── app.py              # navigation and shared limitation notice
├── pages/              # one file per section A-H, plus Methodology
├── services/           # calls into backend, envelope and error handling
├── analytics/          # aggregates from data/
├── components/         # charts, KPI cards, alerts
├── tests/
└── requirements.txt    # streamlit, plotly; keeps root pins untouched
```

## 3. Design decisions that follow from the data and model

1. **Dependent dropdowns.** In the dataset, `JobTitle` fixes department, job level and exempt status; `LocationName` fixes state and region; department fixes function group. The backend accepts impossible combinations. The form will offer only observed combinations.
2. **What-if on linked fields.** Changing `JobLevel` alone can create a record never seen in training. The page will label such scenarios.
3. **Honest score display.** Stored test-set scores run from 0.040 to 0.155, and 784 of 2,000 (39%) are flagged at the 0.10 threshold. Show the score against the threshold, with no "high risk" gauge.
4. **Weak features.** In the permutation importance export, `JobLevel` dominates. The other 11 features are near zero or negative, so most what-if changes should be read as noise-level.
5. **Aggregates only.** The CSV files hold names, emails and sensitive attributes. The dashboard will load an explicit list of non-sensitive columns, and hide groups with fewer than 10 records.
6. **Tenure charts.** Tenure stops at termination for exited employees, so tenure comparisons need a note.

## 4. Limits of the existing backend

- Retention plans live in process memory. They vanish on restart, and in Streamlit every session shares the same store. There is no function to list plans, so the app will keep plan IDs per session. Acceptable for a local demo only.
- Plan-level `approval_status` is not updated when every item is declined or cancelled. The app will show item statuses.
- Without `GEMINI_API_KEY` there is no recommendation, so no plan can be created from one.
- Unless `GEMINI_MODEL` is set, the backend picks the alphabetically first Gemini model listed. Set it explicitly.
- There is no authentication. Keep the app local until it is added.

## 5. Documentation conflicts

- The root `README.md` says predictive modelling is out of scope, and also documents the model.
- The root `README.md` lists `Employee_Attrition_Analysis_EDA_Only.ipynb`; the actual notebook is `Employee_Attrition_Analysis.ipynb`.
- `backend/README.md` refers to `Employee_Attrition_Analysis_Modelling_Improved.ipynb`, which is not in the repository.

## 6. Decisions needed before Stage 1

| # | Question | Proposed answer |
| --- | --- | --- |
| 1 | Architecture A, B or C? | A, Streamlit |
| 2 | Who adds `pyarrow`? | Backend owner, on `main` |
| 3 | Show age-group analytics? | No; age is a rejected model field |
| 4 | Without Gemini, allow HR to write a plan by hand? | No, not in the first version |
| 5 | Local demo or deployed? | Local demo first |

## 7. Stages after approval

1. App shell, navigation, shared components.
2. Service adapter, model loading check, error states.
3. Overview and workforce analytics, with totals checked against the CSV.
4. Assessment form, local and global explanations.
5. Optional Gemini recommendations.
6. Retention plans and what-if analysis.
7. Tests, accessibility, run instructions.
