"""Load and use the serialized notebook model without fitting or changing it."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import (ARTIFACT_DIR, METADATA_FILE, MODEL_FILE, POSITIVE_CLASS,
                     RECORD_SCOPE, REJECTED_FIELDS)
from .schemas import failure, success


class ArtifactError(RuntimeError):
    code = "MISSING_ARTIFACT"


class ArtifactCompatibilityError(ArtifactError):
    code = "INCOMPATIBLE_ARTIFACT"


class InputValidationError(ValueError):
    pass


@dataclass
class ModelBundle:
    model: Any
    features: list[str]
    threshold: float
    constraints: dict
    background: pd.DataFrame
    metadata: dict


def _major_minor(version: str) -> tuple[int, int]:
    parts = re.match(r"^(\d+)\.(\d+)", str(version))
    if not parts:
        raise ArtifactCompatibilityError(f"Cannot parse package version {version!r}.")
    return int(parts.group(1)), int(parts.group(2))


def load_model(artifact_dir: str | Path | None = None) -> ModelBundle:
    """Load and validate a trusted local model artifact. Never trains a model."""
    folder = Path(artifact_dir) if artifact_dir else ARTIFACT_DIR
    model_path = folder / MODEL_FILE.name
    metadata_path = folder / METADATA_FILE.name
    if not model_path.is_file() or not metadata_path.is_file():
        raise ArtifactError(f"Model artifacts are missing from {folder}. Run the notebook artifact export cell first.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactError(f"Could not read model metadata: {exc}") from None
    expected_hash = metadata.get("model_sha256")
    actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if not expected_hash or actual_hash != expected_hash:
        raise ArtifactCompatibilityError("Model artifact checksum does not match model_metadata.json.")
    package_versions = metadata.get("package_versions", {})
    expected_sklearn = package_versions.get("scikit-learn")
    if not expected_sklearn or _major_minor(expected_sklearn) != _major_minor(sklearn.__version__):
        raise ArtifactCompatibilityError(
            f"scikit-learn version mismatch: artifact={expected_sklearn}, runtime={sklearn.__version__}."
        )
    py_major = metadata.get("python_major")
    if py_major != int(platform.python_version_tuple()[0]):
        raise ArtifactCompatibilityError(
            f"Python major version mismatch: artifact={py_major}, runtime={platform.python_version()}.")
    try:
        payload = joblib.load(model_path)
    except Exception as exc:
        raise ArtifactCompatibilityError(f"Could not deserialize trusted model artifact: {exc}") from None
    required = {"model", "features", "threshold", "constraints", "background"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ArtifactCompatibilityError("Serialized model payload is missing required components.")
    if not hasattr(payload["model"], "predict_proba"):
        raise ArtifactCompatibilityError("Serialized estimator does not provide predict_proba.")
    features = list(payload["features"])
    if features != metadata.get("features"):
        raise ArtifactCompatibilityError("Feature metadata differs from the serialized model bundle.")
    threshold = float(payload["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ArtifactCompatibilityError("Stored classification threshold is invalid.")
    if POSITIVE_CLASS not in list(getattr(payload["model"], "classes_", [])):
        raise ArtifactCompatibilityError("Positive class 1 is absent from the estimator.")
    background = payload["background"]
    if not isinstance(background, pd.DataFrame) or list(background.columns) != features or background.empty:
        raise ArtifactCompatibilityError("Explanation reference data is missing or incompatible.")
    return ModelBundle(payload["model"], features, threshold, payload["constraints"],
                       background.copy(), metadata)


def validate_employee_data(employee_data: Any, bundle: ModelBundle) -> pd.DataFrame:
    """Return one ordered row after strict privacy and feature-domain validation."""
    if not isinstance(employee_data, dict):
        raise InputValidationError("employee_data must be an object mapping model feature names to values.")
    forbidden = sorted(set(employee_data) & REJECTED_FIELDS)
    if forbidden:
        raise InputValidationError(f"Rejected identifier, target, outcome or sensitive field(s): {forbidden}.")
    unknown = sorted(set(employee_data) - set(bundle.features))
    if unknown:
        raise InputValidationError(f"Unsupported field(s) are not model inputs: {unknown}.")
    missing = [name for name in bundle.features if name not in employee_data]
    if missing:
        raise InputValidationError(f"Missing required model input feature(s): {missing}.")
    row = {}
    for name in bundle.features:
        value = employee_data[name]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            raise InputValidationError(f"{name}: missing values are not accepted.")
        constraint = bundle.constraints[name]
        kind = constraint["kind"]
        if kind == "boolean":
            if not isinstance(value, (bool, np.bool_)):
                raise InputValidationError(f"{name}: expected Boolean true/false.")
            row[name] = bool(value)
        elif kind in {"integer", "number"}:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise InputValidationError(f"{name}: expected a numeric value.")
            number = float(value)
            if not math.isfinite(number):
                raise InputValidationError(f"{name}: numeric value must be finite.")
            if kind == "integer" and not number.is_integer():
                raise InputValidationError(f"{name}: expected a whole-number value.")
            if not constraint["minimum"] <= number <= constraint["maximum"]:
                raise InputValidationError(
                    f"{name}: value {value!r} is outside [{constraint['minimum']}, {constraint['maximum']}].")
            if "accepted_values" in constraint and int(number) not in constraint["accepted_values"]:
                raise InputValidationError(f"{name}: value must be one of {constraint['accepted_values']}.")
            row[name] = int(number) if kind == "integer" else number
        else:
            accepted = constraint.get("accepted_values", [])
            if value not in accepted:
                raise InputValidationError(f"{name}: value {value!r} is not an observed training category.")
            if accepted and isinstance(accepted[0], bool) and not isinstance(value, (bool, np.bool_)):
                raise InputValidationError(f"{name}: expected a Boolean category value.")
            if accepted and isinstance(accepted[0], str) and not isinstance(value, str):
                raise InputValidationError(f"{name}: expected a string category value.")
            row[name] = value
    return pd.DataFrame([row], columns=bundle.features)


def predict_employee(employee_data: dict, bundle: ModelBundle | None = None) -> dict:
    try:
        model = bundle or load_model()
    except ArtifactCompatibilityError as exc:
        return failure("INCOMPATIBLE_ARTIFACT", str(exc))
    except ArtifactError as exc:
        return failure("MISSING_ARTIFACT", str(exc))
    try:
        frame = validate_employee_data(employee_data, model)
    except InputValidationError as exc:
        return failure("INVALID_INPUT", str(exc), {"required_features": model.features})
    try:
        score = float(model.model.predict_proba(frame)[0, list(model.model.classes_).index(POSITIVE_CLASS)])
        classification = int(score >= model.threshold)
    except Exception:
        return failure("PREDICTION_FAILED", "The existing fitted estimator could not score this record.")
    data = {"attrition_score": score, "classification": classification,
            "threshold": model.threshold, "positive_class": POSITIVE_CLASS,
            "record_scope": RECORD_SCOPE,
            "limitations": ["The dataset is synthetic and retrospective.",
                "This score is not a verified forecast for a current employee.",
                "Model performance is modest; do not use this score alone for employment decisions."]}
    return success(data, {"model_version": model.metadata["model_version"],
                          "selected_model": model.metadata["selected_model"],
                          "probability_calibrated": model.metadata["probability_calibrated"]})


def predict_multiple_employees(employee_records: Any, bundle: ModelBundle | None = None) -> dict:
    if not isinstance(employee_records, list):
        return failure("INVALID_INPUT", "employee_records must be a list of employee objects.")
    if len(employee_records) == 0:
        return failure("INVALID_INPUT", "employee_records cannot be empty.")
    try:
        model = bundle or load_model()
    except ArtifactCompatibilityError as exc:
        return failure("INCOMPATIBLE_ARTIFACT", str(exc))
    except ArtifactError as exc:
        return failure("MISSING_ARTIFACT", str(exc))
    records = []
    for index, record in enumerate(employee_records):
        result = predict_employee(record, model)
        records.append({"record_index": index, **result})
    return success({"records": records,
                    "successful_count": sum(item["success"] for item in records),
                    "failed_count": sum(not item["success"] for item in records)},
                   {"model_version": model.metadata["model_version"], "record_scope": RECORD_SCOPE})
