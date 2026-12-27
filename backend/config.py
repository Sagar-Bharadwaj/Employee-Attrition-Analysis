"""Project paths and policy constants for the reusable prediction backend."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "attrition_model_v1.joblib"
METADATA_FILE = ARTIFACT_DIR / "model_metadata.json"
MODEL_VERSION = "employee-attrition-gb-1.0.0"
POSITIVE_CLASS = 1
RECORD_SCOPE = "Synthetic retrospective analysis; not a verified forecast for a current employee."
CAUSAL_LIMITATION = (
    "Model scores and explanations do not establish causes; predictions must not be used alone "
    "for employment decisions."
)

REJECTED_FIELDS = {
    "EmployeeID", "FirstName", "LastName", "Email", "ManagerID", "ManagerName",
    "AttritionFlag", "ActualAttritionFlag", "EmploymentStatus", "AttritionStatus",
    "TerminationDate", "TerminationType", "PredictedAttritionProbability", "PredictedClass",
    "ClassificationThreshold", "RiskCategory", "Gender", "GenderIdentity", "Ethnicity",
    "Age", "BirthDate", "VeteranStatus", "DisabilityStatus", "MaritalStatus",
}
