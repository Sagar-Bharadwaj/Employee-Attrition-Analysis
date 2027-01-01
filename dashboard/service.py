"""Thin adapter over the backend package. No model logic lives here."""
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backend  # noqa: E402

from analytics import input_links  # noqa: E402

CHOSEN = ["JobTitle", "LocationName", "WorkerType", "EmploymentType", "FTE", "RemoteStatus"]
MESSAGES = {
    "MISSING_ARTIFACT": "A required model file is missing, so no score can be produced.",
    "INCOMPATIBLE_ARTIFACT": "The saved model cannot be loaded in this Python environment. "
                             "Install dashboard/requirements.txt and restart the app.",
    "PREDICTION_FAILED": "The record could not be scored. Your inputs are unchanged; try again.",
    "SERVICE_UNAVAILABLE": "AI recommendations are unavailable (Gemini key, package, quota or network).",
    "NOT_FOUND": "This plan is not available. Plans are lost when the app restarts.",
}


def message(error: dict) -> str:
    """Safe text for users: only input errors pass the backend wording through."""
    return error["message"] if error["code"] == "INVALID_INPUT" else MESSAGES.get(error["code"], "The request failed.")


@lru_cache(maxsize=1)
def constraints() -> dict:
    path = ROOT / "data" / "what_if_analysis" / "Scenario_Input_Constraints.json"
    return json.loads(path.read_text(encoding="utf-8"))["feature_constraints"]


def options() -> dict:
    rules = constraints()
    result = {name: sorted(rules[name]["accepted_values"]) for name in CHOSEN if name != "FTE"}
    result["FTE"] = [v for v in (0.6, 0.8, 1.0) if rules["FTE"]["minimum"] <= v <= rules["FTE"]["maximum"]]
    return result


def record_from_form(form, prefix: str = "") -> dict:
    """Build the 12 model inputs from the six chosen values. The backend validates the result."""
    record = {name: form.get(prefix + name, "") for name in CHOSEN}
    try:
        record["FTE"] = float(record["FTE"])
    except ValueError:
        pass
    links = input_links()
    record.update(links["JobTitle"].get(record["JobTitle"], {}))
    record.update(links["LocationName"].get(record["LocationName"], {}))
    return record


_bundle = None


def bundle():
    """Load once; a failed load is retried on the next request."""
    global _bundle
    if _bundle is None:
        try:
            _bundle = backend.load_model()
        except Exception:
            return None  # backend functions then report the reason in their envelope
    return _bundle
