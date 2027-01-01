# Attrition Dashboard

A local, server-rendered Flask web application over the existing `backend/` Python package. Charts are drawn with HTML, CSS, and inline SVG, requiring no internet connection or external CDN.

For project overview, model evaluation metrics, and limitations, see the [root README](../README.md).

## Run Locally (Windows PowerShell)

From the project root (Python **3.14.2** recommended to match `backend/artifacts/model_metadata.json`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Open `http://127.0.0.1:5000`.

## Visible Navigation Pages

| Page | Route | Summary |
| --- | --- | --- |
| Overview | `/` | Aggregate KPIs, summary pie charts, group breakdowns, and adaptive-bin score histogram (`>= 10` records per bin) |
| Workforce | `/workforce` | Filtered workforce breakdowns with primary and complementary small-group suppression (`< 10` records) |
| Assessment | `/assessment` | Anonymous 12-feature input form, score vs. `0.10` threshold, and local Shapley explanation |
| Feature Importance | `/importance` | Held-out global permutation importance chart and table |
| What-if Analysis | `/whatif` | Hypothetical scenario comparison and one-feature sensitivity analysis |
| Methodology | `/methodology` | Model summary, test-set confusion matrix, metrics, and limitations |

## Retained (Hidden) Routes

The following routes remain implemented and intact for backend completeness, but are **intentionally hidden from the main navigation** (and from the Assessment follow-up links):

- **AI Recommendations** (`/recommendations`) — optional Gemini integration (requires `google-genai` and `GEMINI_API_KEY`; plans are created only when the user checks the save-plan box).
- **Retention Plans** (`/plans`) — process-local approval and descriptive outcome tracking.

No routes, templates, Gemini integration, retention-plan logic, dependencies, or session handling have been removed.

## Environment Variables

- `PORT` — local HTTP port (default `5000`).
- `DASHBOARD_SECRET_KEY` — fixed secret key for session cookies (defaults to an ephemeral random key on startup).
- `DASHBOARD_COOKIE_SECURE` — set to `true` when serving over HTTPS (default `false` for local HTTP).
- `DASHBOARD_COOKIE_SAMESITE` — cookie `SameSite` policy (default `Lax`).
- `GEMINI_API_KEY` and `GEMINI_MODEL` — optional; used only by the retained `/recommendations` route.

## Tests

From the project root:

```powershell
python -m unittest discover -s dashboard/tests -v
```

## Local-Demo Scope

Employee assessment state and retention plans are stored in **process-local memory** (lost on restart and not shared across workers). Only an opaque session ID and CSRF token are placed in the client cookie. Authentication, a production WSGI server, HTTPS, durable storage, and a fixed `DASHBOARD_SECRET_KEY` are required before any non-local deployment.
