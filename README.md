# Employee Attrition Analysis

## Project Overview

This project explores employee attrition patterns in a synthetic Human
Resources (HR) dataset using Python, data cleaning, feature engineering,
exploratory data analysis (EDA), and data visualization.

The current project scope is **descriptive analysis only**. It examines
how attrition records vary across employee demographics, departments,
job roles, tenure, compensation, performance, engagement, and
promotion-related attributes. The analysis summarizes patterns and
associations in the available data.

**Predictive modelling is not included in the current project scope.**

## Project Objectives

-   Understand the structure and quality of the HR dataset.
-   Identify missing values, duplicate records, data-type issues, and
    potentially inconsistent records.
-   Clean and prepare the dataset while retaining meaningful missing
    values.
-   Create derived features that support descriptive analysis.
-   Explore overall attrition patterns and compare groups of employees.
-   Visualize differences across departments, job roles, tenure,
    demographics, compensation, performance, engagement, and promotions.
-   Examine correlations among selected numerical variables.
-   Summarize key observations from the exploratory analysis.
-   Export an analysis-ready dataset for further use.

## Dataset

The project uses a synthetic HR Analytics dataset containing **10,000
employee records and 95 original columns**.

**Original dataset repository:**\
https://github.com/Ayeohkayy/synthetic-hr-analytics-database

The dataset contains employee-level information relating to
demographics, employment history, department, job role, compensation,
performance, engagement, promotions, and other HR attributes.

The target column used to distinguish employee status is
`AttritionFlag`:

-   `0` -- Active employee
-   `1` -- Terminated employee

The dataset is synthetic and is used for academic analysis.

## Tools and Technologies

-   **Python** -- Core programming language
-   **Pandas** -- Data manipulation and analysis
-   **NumPy** -- Numerical operations
-   **Matplotlib** -- Data visualization
-   **Seaborn** -- Statistical visualization
-   **Jupyter Notebook / Google Colab** -- Notebook execution
-   **Visual Studio Code** -- Local development

## Project Workflow

### 1. Problem Statement and Business Understanding

-   Define the employee attrition analysis problem.
-   Establish the objectives and descriptive questions to be explored.
-   Identify the target column and relevant HR attributes.

### 2. Dataset Description and Loading

-   Load the employee-level dataset.
-   Review its dimensions, columns, and data types.
-   Understand the target variable and the available employee
    attributes.

### 3. Initial Data Exploration

-   Inspect the dataset structure and descriptive statistics.
-   Examine missing values across columns.
-   Check for duplicate rows and duplicate employee IDs.
-   Review the distribution of active and terminated employee records.

### 4. Data Cleaning and Preprocessing

-   Convert date-related columns into datetime format.
-   Validate date fields and employment timelines.
-   Identify potentially implausible employee records.
-   Check employment-date inconsistencies.
-   Review categorical data consistency.
-   Validate numerical and salary-related fields.
-   Recheck the dataset after cleaning.
-   Retain meaningful missing values where they represent unavailable or
    structurally inapplicable information.

### 5. Feature Engineering

Create derived columns to support the exploratory analysis, including:

-   Age groups
-   Tenure groups
-   Salary quartiles
-   Salary ratio
-   Promotion-related indicators
-   Years since the recorded last promotion
-   Readable employee-status labels

### 6. Exploratory Data Analysis and Visualizations

Explore and visualize employee attrition patterns through:

-   Overall active and terminated employee distribution
-   Attrition by department and job role
-   Attrition by job level and other employment characteristics
-   Tenure-group comparisons
-   Demographic comparisons
-   Salary and compensation comparisons
-   Performance and engagement measures
-   Promotion-related comparisons

### 7. Correlation Analysis

-   Examine correlations between selected numerical attributes.
-   Visualize relationships between numerical variables and the
    attrition indicator.
-   Interpret correlations as associations, not evidence of cause and
    effect.

### 8. Key Findings

Summarize the main patterns observed in the dataset and identify areas
that may warrant further investigation.

### 9. Exporting the Analysis-Ready Dataset

The notebook prepares and exports an analysis-ready employee dataset
containing the original fields and derived features created during the
analysis. The exported file is named:

`Employee_Attrition_Analysis_Ready.csv`

The file is saved in the notebook's working directory.

## Current Project Structure

``` text
Employee-Attrition-Analysis/
│
├── data/
│   └── Employee_Attrition_Analysis_Dataset.csv
│
├── notebook/
│   └── Employee_Attrition_Analysis_EDA_Only.ipynb
│
├── README.md
└── requirements.txt
```

The exact folder and file names may differ depending on how the project
is organized in the local repository. The analysis-ready CSV is
generated when the notebook is run.

## How to Run the Project

### Option 1: Google Colab

1.  Open the notebook in Google Colab.
2.  Run the cells sequentially, from top to bottom.
3.  If prompted, upload `Employee_Attrition_Analysis_Dataset.csv`.
4.  Review the data-cleaning outputs, analysis summaries, and
    visualizations.
5.  The analysis-ready CSV is generated at the end of the notebook.

### Option 2: Jupyter Notebook or Visual Studio Code

1.  Clone or download the project repository.
2.  Install the required Python libraries.
3.  Place the dataset in the `data/` folder, or update the dataset path
    in the notebook's data-loading section.
4.  Open `Employee_Attrition_Analysis_EDA_Only.ipynb` in Jupyter
    Notebook or VS Code.
5.  Run all cells sequentially.

## Installation

Install the required libraries using:

``` bash
pip install -r requirements.txt
```

The notebook uses the following Python libraries:

``` text
pandas
numpy
matplotlib
seaborn
```

If needed, install them directly using:

``` bash
pip install pandas numpy matplotlib seaborn
```

## Current Project Architecture and Status

The current working notebook is `notebook/Employee_Attrition_Analysis.ipynb`. It preserves the original EDA and adds the selected model plus Stages 1–5. The model is the existing Gradient Boosting pipeline with preprocessing and a validation-selected threshold of 0.10. The backend loads its fitted artifact; normal prediction requests do not retrain.

```text
backend/
├── artifacts/
│   ├── attrition_model_v1.joblib
│   ├── model_metadata.json
│   └── notebook_prediction_fixtures.json
├── config.py
├── explainability.py
├── interventions.py
├── prediction.py
├── recommendations.py
├── scenario_analysis.py
├── schemas.py
├── tests/test_backend.py
└── README.md

integration/
├── documentation/
│   ├── BACKEND_FRONTEND_CONTRACT.md
│   ├── DASHBOARD_INTEGRATION_GUIDE.md
│   └── backend_functions.json
├── examples/
└── schemas/

notebook/Employee_Attrition_Analysis.ipynb
data/model_explainability/
data/hr_recommendations/
data/retention_interventions/
data/what_if_analysis/
```

The `integration/` directory is a handoff package for a separate dashboard developer. It contains contracts, JSON Schemas, anonymous examples, and schema/function validation tests. No dashboard, frontend, UI, or HTTP API is included.

## Explainability, Recommendations, and Interventions

Stage 1 provides held-out global permutation importance and anonymous employee-level approximate interventional Shapley contributions. Importances and contributions describe fitted-model behavior; they do not establish causal factors.

Stage 2 provides optional Google Gemini recommendations through the `google-genai` SDK. The API key is read from the environment variable `GEMINI_API_KEY`. Without credentials, the backend reports `SERVICE_UNAVAILABLE`; it does not invent or label mock text as genuine output. Human review remains required.

Stage 3 maps explicit recommendation categories to voluntary intervention options. Plans start Proposed and require a human approval transition. The backend currently stores plans in process memory, not durable storage. Interventions are not proven retention strategies; descriptive tracking does not establish effectiveness.

## What-if Analysis

Stage 4 applies valid hypothetical changes to the fitted model inputs and compares the resulting model scores. **A hypothetical change in model inputs is not evidence that making that real-world change would cause attrition risk to decrease.** Scenario scores are sensitivity experiments, not real outcomes or causal effects.

## Reusable Backend

`backend/` exposes single and batch prediction, local/global explainability, optional Gemini recommendations, retention plan tracking, scenario comparison, feature sensitivity, and a unified `analyze_employee` function. Responses use JSON-compatible `success`, `data`, `error`, and `metadata` fields. See [`backend/README.md`](backend/README.md) for Python usage and [`integration/documentation/DASHBOARD_INTEGRATION_GUIDE.md`](integration/documentation/DASHBOARD_INTEGRATION_GUIDE.md) for the framework-neutral handoff.

The serialized estimator includes its fitted preprocessing pipeline. Its metadata records model version, selected features, positive class, threshold, package versions, and checksum. Load only the trusted project artifact. It was exported with Python 3.14.2 and scikit-learn 1.9.1; compatibility rules are enforced by `backend.load_model()`.

## Installation and Tests

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

Run the backend and integration suites:

```bash
python -m unittest discover -s backend/tests -v
python -m unittest discover -s integration/tests -v
```

The backend test suite verifies the saved model in a fresh process and compares predictions with 24 anonymous notebook fixtures. Integration tests validate every published example against its JSON Schema, check documented function names, test error and missing-Gemini behavior, and scan exported examples for sensitive fields and credentials.

## Known Limitations

- The dataset is synthetic and cross-sectional. Scores are retrospective assessments, not verified forecasts for current employees.
- Predictive performance is modest, and the selected model is not calibrated. A score is not certainty.
- Feature importance and local contributions do not establish causes.
- Gemini recommendations require human review and can be unavailable when credentials, SDK access, quota, or a supported model are missing.
- Retention plans are process-local and are lost on restart until a durable store is added by the application team.
- Interventions are not validated as effective retention strategies.
- What-if changes measure model sensitivity, not real-world intervention effects.
- Predictions, explanations, recommendations, interventions, and scenario results must never be used alone for employment decisions.

## Notes and Limitations

-   The dataset is synthetic and does not represent actual employees or
    a real organization.
-   The percentage of terminated records in this dataset should not
    automatically be interpreted as an annual employee attrition rate.
-   Missing values may be meaningful. For example, an active employee
    may not have a termination date.
-   Some records or values may require cautious interpretation because
    the dataset is synthetic.
-   Differences between employee groups and correlations show
    associations in the available data; they do not establish causation.
-   The analysis is descriptive and does not predict which employees may
    leave in the future.
-   The notebook and project status described here cover the work
    completed up to exploratory data analysis, correlation analysis, key
    findings, and preparation of the analysis-ready dataset.

## Project Status

**Completed within the current scope:**

-   Business understanding and problem definition
-   Dataset loading and initial exploration
-   Missing-value and duplicate analysis
-   Data cleaning and preprocessing
-   Feature engineering
-   Exploratory data analysis and visualizations
-   Correlation analysis
-   Key findings
-   Analysis-ready dataset export

**Not included in the current scope:** predictive modelling, model
training, and model evaluation.
