# Attrition dashboard

A local Flask web application over the existing `backend/` package. Charts are drawn with HTML, CSS, and inline SVG, so no internet connection or CDN is required.

## Run locally

From the project root (Python 3.14.2 recommended to match `backend/artifacts/model_metadata.json`):

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Open `http://127.0.0.1:5000`.

`dashboard/requirements.txt` includes the root `requirements.txt` (which pins the model stack plus `pyarrow==24.0.0`) and `flask>=3.0,<4`.

## Optional environment variables

- `GEMINI_API_KEY` and `GEMINI_MODEL` — optional; enable AI recommendations. Core ML prediction, explanations, and what-if analysis work without them.
- `DASHBOARD_SECRET_KEY` — fixed secret key for session cookies (defaults to an ephemeral random key on startup).
- `DASHBOARD_COOKIE_SECURE` — set to `true` when serving over HTTPS (defaults to `false` for local HTTP).
- `DASHBOARD_COOKIE_SAMESITE` — cookie `SameSite` policy (defaults to `Lax`).
- `PORT` — server port (defaults to `5000`).

## Pages

1. `/` — Overview
2. `/workforce` — Workforce analytics (groups with fewer than 10 records are hidden)
3. `/assessment` — Employee assessment & local Shapley explanation
4. `/importance` — Global feature importance
5. `/recommendations` — Optional AI recommendations (plans are saved **only** when the checkbox is checked)
6. `/plans` — Retention plan approval and descriptive outcome tracking
7. `/whatif` — Hypothetical scenario comparison and one-feature sensitivity
8. `/methodology` — Model evaluation and limitations

## Test

```bash
python -m unittest discover -s dashboard/tests -v
```

## Before any non-local deployment

This is a **local demo only**. Employee assessment state and retention plans are stored in **process-local memory** (lost on restart, not shared across workers). Only an opaque session ID and CSRF token are stored in the client cookie. Before deployment, add authentication/authorization, a production WSGI server, HTTPS, durable storage for sessions and retention plans, and a fixed `DASHBOARD_SECRET_KEY`.
