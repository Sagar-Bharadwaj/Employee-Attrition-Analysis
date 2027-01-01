"""Employee Attrition dashboard. Run: python dashboard/app.py"""
import hmac
import os
import secrets
import threading
from collections import OrderedDict

from flask import Flask, abort, redirect, render_template, request, session, url_for

import analytics
import service
from service import backend

app = Flask(__name__)
app.secret_key = os.environ.get("DASHBOARD_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE=os.environ.get("DASHBOARD_COOKIE_SAMESITE", "Lax"),
    SESSION_COOKIE_SECURE=os.environ.get("DASHBOARD_COOKIE_SECURE", "").lower() in {"1", "true", "yes"},
    MAX_CONTENT_LENGTH=64 * 1024,
)

# Process-local server-side session store so employee assessment inputs never leave
# the server in readable signed cookies. Suitable for local single-process demos only.
_SESSION_LOCK = threading.Lock()
_SESSION_STORE: OrderedDict[str, dict] = OrderedDict()
_MAX_SESSIONS = 256


def _state() -> dict:
    sid = session.get("sid")
    with _SESSION_LOCK:
        if not sid or sid not in _SESSION_STORE:
            sid = secrets.token_urlsafe(32)
            session["sid"] = sid
            _SESSION_STORE[sid] = {"record": None, "plans": [], "notice": None}
            while len(_SESSION_STORE) > _MAX_SESSIONS:
                _SESSION_STORE.popitem(last=False)
        else:
            _SESSION_STORE.move_to_end(sid)
        return _SESSION_STORE[sid]


PAGES = [("overview", "Overview"), ("workforce", "Workforce"), ("assessment", "Assessment"),
         ("importance", "Feature importance"), ("recommendations", "AI recommendations"),
         ("plans", "Retention plans"), ("whatif", "What-if"), ("methodology", "Methodology")]


@app.before_request
def protect_forms():
    _state()
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST":
        submitted = request.form.get("csrf", "")
        expected = session.get("csrf", "")
        if not submitted or not expected or not hmac.compare_digest(submitted, expected):
            abort(400)


@app.context_processor
def shared():
    return {"pages": PAGES, "csrf": session.get("csrf"), "message": service.message}


def form_context(record=None):
    return {"options": service.options(), "links": analytics.input_links(), "record": record or {}}


@app.get("/")
def overview():
    frame = analytics.workforce()
    return render_template("overview.html", totals=analytics.totals(frame),
                           charts=[analytics.breakdown(frame, c) for c in ("DepartmentName", "TenureGroup", "JobLevel")],
                           histogram=analytics.score_histogram(),
                           pies=[analytics.status_pie(frame),
                                 analytics.terminations_pie(frame, "DepartmentName"),
                                 analytics.composition_pie(frame, "FunctionGroup"),
                                 analytics.composition_pie(frame, "RemoteStatus")])


@app.get("/workforce")
def workforce():
    chosen = {c: request.args.get(c, "") for c in analytics.FILTERS}
    dimension = request.args.get("dimension", "DepartmentName")
    if dimension not in analytics.DIMENSIONS:
        dimension = "DepartmentName"
    frame = analytics.filtered(chosen)
    return render_template("workforce.html", totals=analytics.totals(frame), chosen=chosen,
                           choices=analytics.filter_options(), dimensions=analytics.DIMENSIONS,
                           dimension=dimension, chart=analytics.breakdown(frame, dimension),
                           pies=[analytics.composition_pie(frame, dimension),
                                 analytics.terminations_pie(frame, dimension),
                                 analytics.status_pie(frame)],
                           min_group=analytics.MIN_GROUP)


@app.route("/assessment", methods=["GET", "POST"])
def assessment():
    state = _state()
    record, prediction, explanation = state["record"], None, None
    if request.method == "POST":
        record = service.record_from_form(request.form)
        model = service.bundle()
        prediction = backend.predict_employee(record, model)
        if prediction["success"]:
            state["record"] = record
            explanation = backend.explain_employee(record, model)
    return render_template("assessment.html", prediction=prediction, explanation=explanation, **form_context(record))


@app.get("/importance")
def importance():
    return render_template("importance.html", result=backend.get_global_feature_importance())


@app.route("/recommendations", methods=["GET", "POST"])
def recommendations():
    state = _state()
    record, result, saved_plan_id = state["record"], None, None
    plan_error = None
    if request.method == "POST" and record:
        result = backend.generate_recommendations(record, service.bundle())
        if result["success"] and request.form.get("save_plan"):
            created = backend.create_retention_plan(result["data"]["recommendation"])
            if created["success"]:
                saved_plan_id = created["data"]["plan_id"]
                state["plans"].append(saved_plan_id)
            else:
                plan_error = created
    return render_template("recommendations.html", record=record, result=result,
                           saved_plan_id=saved_plan_id, plan_error=plan_error)


@app.get("/plans")
def plans():
    state = _state()
    loaded = [backend.get_retention_plan(p) for p in state["plans"]]
    items = [{"plan": r["data"], "summary": backend.get_retention_summary(r["data"]["plan_id"])["data"]}
             for r in loaded if r["success"]]
    from backend.interventions import TRANSITIONS
    notice = state["notice"]
    state["notice"] = None
    return render_template("plans.html", items=items, lost=len(loaded) - len(items),
                           transitions=TRANSITIONS, notice=notice)


@app.post("/plans/<plan_id>/<intervention_id>/status")
def plan_status(plan_id, intervention_id):
    state = _state()
    if plan_id not in state["plans"]:
        abort(404)
    result = backend.update_retention_plan(plan_id, intervention_id, request.form.get("status", ""),
                                           approved_by=request.form.get("approved_by") or None)
    state["notice"] = "Status updated." if result["success"] else service.message(result["error"])
    return redirect(url_for("plans"))


@app.post("/plans/<plan_id>/<intervention_id>/outcome")
def plan_outcome(plan_id, intervention_id):
    state = _state()
    if plan_id not in state["plans"]:
        abort(404)
    outcome = {k: request.form[k].strip() for k in ("employee_participation", "hr_observations")
               if request.form.get(k, "").strip()}
    result = backend.record_retention_outcome(plan_id, intervention_id, outcome)
    state["notice"] = "Observation recorded." if result["success"] else service.message(result["error"])
    return redirect(url_for("plans"))


@app.route("/whatif", methods=["GET", "POST"])
def whatif():
    state = _state()
    record = state["record"]
    comparison = sensitivity = None
    feature = request.form.get("feature", "JobLevel")
    if request.method == "POST" and record:
        model = service.bundle()
        if request.form.get("action") == "sensitivity":
            rule = service.constraints().get(feature, {})
            values = service.options().get(feature) if feature == "FTE" else rule.get("accepted_values", [])
            sensitivity = backend.analyze_sensitivity(record, feature, values, model)
        else:
            scenarios = []
            for n in (1, 2, 3):
                chosen = {k: request.form.get(f"s{n}_{k}", "") for k in service.CHOSEN}
                if not any(chosen.values()):
                    continue
                merged = {k: chosen[k] or str(record[k]) for k in service.CHOSEN}
                changed = service.record_from_form(merged)
                scenarios.append({"scenario_name": f"Scenario {n}",
                                  "changes": {k: v for k, v in changed.items() if record.get(k) != v}})
            if scenarios:
                comparison = backend.compare_scenarios(record, scenarios, model)
    return render_template("whatif.html", record=record, comparison=comparison, sensitivity=sensitivity,
                           feature=feature, features=list(service.constraints()), options=service.options())


@app.get("/methodology")
def methodology():
    c = analytics.confusion()
    flagged = analytics.pie("Records the model flagged",
                            [("Actually terminated", c["tp"]), ("Actually active (false alarm)", c["fp"])])
    caught = analytics.pie("Terminated records",
                           [("Flagged by the model", c["tp"]), ("Missed", c["fn"])])
    return render_template("methodology.html", c=c, pies=[flagged, caught])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
