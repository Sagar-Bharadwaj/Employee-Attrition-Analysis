"""Local model explanations using the same positive-class score pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from .config import CAUSAL_LIMITATION, RECORD_SCOPE, PROJECT_ROOT
from .prediction import ArtifactError, ModelBundle, load_model, validate_employee_data
from .schemas import failure, success


def explain_employee(employee_data: dict, bundle: ModelBundle | None = None,
                     permutations_per_reference: int = 4, seed: int = 2718) -> dict:
    """Estimate interventional Shapley values from the artifact's training-only background."""
    try:
        model = bundle or load_model()
        row = validate_employee_data(employee_data, model)
    except ArtifactError as exc:
        return failure(getattr(exc, "code", "MISSING_ARTIFACT"), str(exc))
    except (TypeError, ValueError) as exc:
        return failure("INVALID_INPUT", str(exc))
    if not isinstance(permutations_per_reference, int) or permutations_per_reference < 1:
        return failure("INVALID_INPUT", "permutations_per_reference must be a positive integer.")
    features = model.features
    background = model.background
    positive_index = list(model.model.classes_).index(1)
    rng = np.random.default_rng(seed)
    contributions = np.zeros(len(features), dtype=float)
    path_count = 0
    for _, reference in background.iterrows():
        for _ in range(permutations_per_reference):
            order = rng.permutation(len(features))
            current = reference.copy()
            states = [current.copy()]
            for feature_index in order:
                name = features[feature_index]
                current[name] = row.iloc[0][name]
                states.append(current.copy())
            scores = model.model.predict_proba(pd.DataFrame(states, columns=features))[:, positive_index]
            for position, feature_index in enumerate(order):
                contributions[feature_index] += float(scores[position + 1] - scores[position])
            path_count += 1
    contributions /= path_count
    base_score = float(model.model.predict_proba(background)[:, positive_index].mean())
    prediction = float(model.model.predict_proba(row)[:, positive_index][0])
    residual = prediction - (base_score + float(contributions.sum()))
    data = {
        "record_scope": RECORD_SCOPE,
        "predicted_attrition_score": prediction,
        "base_positive_class_score": base_score,
        "contributions": [
            {"feature": name, "observed_value": row.iloc[0][name],
             "model_contribution": float(contributions[index])}
            for index, name in enumerate(features)
        ],
        "reconstruction_residual": float(residual),
        "method": "Approximate interventional Shapley with training-only background",
        "paths_evaluated": path_count,
        "interpretation": "Contributions describe how this fitted model score changes relative to a training background; they do not establish causes or employee intent.",
        "limitations": ["The synthetic dataset and model are retrospective.",
                        "The model may learn weak or spurious relationships.", CAUSAL_LIMITATION],
    }
    return success(data, {"model_version": model.metadata["model_version"]})


def get_global_feature_importance() -> dict:
    """Return Stage 1 held-out permutation importance without executing the notebook."""
    path = PROJECT_ROOT / "data" / "model_explainability" / "Global_Feature_Importance.csv"
    if not path.is_file():
        return failure("MISSING_ARTIFACT", "Global feature importance export is missing.")
    try:
        table = pd.read_csv(path)
        required = ["Rank", "Feature", "Mean PR-AUC decrease", "Repeat standard deviation"]
        if any(column not in table.columns for column in required):
            return failure("INCOMPATIBLE_ARTIFACT", "Global feature importance export has an unexpected schema.")
        records = table[required].to_dict(orient="records")
        return success({"method": "Held-out permutation importance; original input features",
                        "metric": "Mean decrease in held-out test PR-AUC after permutation",
                        "features": records,
                        "interpretation": "Predictive reliance in this retrospective test sample, not causal effects."},
                       {"record_scope": RECORD_SCOPE})
    except Exception as exc:
        return failure("INCOMPATIBLE_ARTIFACT", f"Could not read global feature importance: {exc}")
