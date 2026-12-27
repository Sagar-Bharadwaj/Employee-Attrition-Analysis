# Employee Attrition Analysis

## Project Overview

This project focuses on analyzing employee attrition using Python and data analytics techniques. The objective is to identify patterns and factors associated with employees leaving an organization by examining employee demographics, job roles, compensation, performance, engagement, tenure, and other HR-related attributes.

The project combines data exploration, data-quality assessment, feature engineering, visual analysis, and exploratory classification to develop a clearer understanding of workforce patterns and the factors associated with employee attrition.

## Project Objectives

- Understand employee attrition patterns.
- Explore workforce demographics and employment characteristics.
- Analyze relationships between employee attributes and attrition.
- Compare attrition patterns across departments, job roles, tenure groups, compensation bands, and other employee characteristics.
- Examine performance, engagement, promotion, and learning-related measures.
- Identify factors that may be associated with employee turnover.
- Develop data-driven insights that may help inform employee retention discussions.
- Evaluate machine-learning classification models for distinguishing active and terminated employee records.

## Dataset

The project uses a synthetic HR Analytics dataset containing **10,000 employee records and 95 columns**.

**Original Dataset Repository:**  
https://github.com/Ayeohkayy/synthetic-hr-analytics-database

The original dataset contains multiple interconnected HR tables, which were consolidated into an employee-level dataset for analysis.

The target variable used in this project is `AttritionFlag`:

- `0` – Active employee
- `1` – Terminated employee

The dataset also includes information relating to employee demographics, employment history, department, job role, compensation, performance, engagement, promotions, and other HR measures.

## Tools and Technologies

- **Python** – Core programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine-learning pipelines, classification models, and model evaluation
- **Jupyter Notebook / Google Colab** – Development and execution environment
- **Visual Studio Code** – Local development and project management

## Project Workflow

### 1. Business Understanding and Dataset Description

- Define the business problem and project objectives.
- Identify the target variable and relevant business questions.
- Understand the dataset structure and available attributes.

### 2. Initial Data Exploration

- Inspect dataset dimensions, column names, and data types.
- Generate descriptive statistics.
- Examine the distribution of the target variable.
- Understand the overall composition of the employee records.

### 3. Data Cleaning and Preprocessing

- Identify missing values and duplicate records.
- Convert date-related columns into datetime format.
- Validate date fields and employment timelines.
- Examine potentially implausible employee records.
- Check categorical consistency and numerical ranges.
- Inspect salary and compensation-related fields.
- Preserve values that may be legitimately missing rather than automatically deleting or imputing them.

### 4. Feature Engineering

Create derived variables to support descriptive analysis, including:

- Age groups
- Tenure groups
- Salary quartiles
- Salary ratio
- Promotion-related indicators
- Years since the recorded last promotion
- Readable employment-status labels

### 5. Exploratory Data Analysis (EDA)

Analyze employee attrition patterns through visualizations and grouped comparisons, including:

- Overall active and terminated employee distribution
- Recorded termination types and termination trends over time
- Department-wise and job-role-wise attrition
- Job level, function group, work arrangement, and employment type
- Tenure and age-group comparisons
- Gender, marital status, and education-related comparisons
- Compensation and salary comparisons
- Performance, engagement, manager effectiveness, promotion, learning, and leave-related measures

### 6. Correlation Analysis

- Examine correlations between selected numerical variables and the target variable.
- Visualize relationships between numerical attributes.
- Interpret correlation as association rather than causation.

### 7. Key Findings

Summarize the main patterns observed during the analysis and highlight areas that may warrant further investigation.

### 8. Exploratory Predictive Modelling

Evaluate classification models for distinguishing active and terminated employee records using selected workforce attributes.

The models considered are:

- Logistic Regression
- Random Forest
- Gradient Boosting

The modelling workflow includes:

- Training and test data separation
- Numerical and categorical preprocessing pipelines
- Missing-value imputation
- Feature scaling and categorical encoding
- Stratified cross-validation on the training data
- Held-out test-set evaluation
- Confusion matrix and classification report
- ROC curve and ROC-AUC comparison
- Permutation feature importance

Model performance is assessed using accuracy, precision, recall, F1-score, and ROC-AUC.

**Important modelling limitation:** The dataset is a cross-sectional snapshot and does not provide a consistent historical prediction date for every employee attribute. Therefore, the models are used for exploratory retrospective classification of the available records. Their results should not be interpreted as validated forecasts of future employee attrition or used to make decisions about individual employees.

### 9. Export

Save the analysis-ready employee dataset, including the descriptive features created during the analysis, for further exploration and reproducibility.

The notebook generates `Employee_Attrition_Analysis_Ready.csv` in its working directory. In Google Colab, the file is offered for download; in a local Jupyter Notebook or VS Code environment, it is saved to the current working directory.

## Project Structure

```text
Employee-Attrition-Analysis/
│
├── data/
│   ├── Employee_Attrition_Analysis_Dataset.csv
│   └── Employee_Attrition_Cleaned.csv
│
├── notebook/
│   └── Employee_Attrition_Analysis.ipynb
│
├── README.md
└── requirements.txt
```

`Employee_Attrition_Cleaned.csv` may be included if the cleaned dataset is part of the repository. The analysis-ready dataset is generated when the notebook is executed and does not need to be committed unless required for the project.

## Running the Project

The notebook supports both **Google Colab** and **local Jupyter Notebook / VS Code** environments. The data-loading cell detects the environment automatically.

### Option 1: Google Colab

1. Open the project notebook in Google Colab.
2. Run the notebook cells from top to bottom.
3. When prompted, upload `Employee_Attrition_Analysis_Dataset.csv`.
4. Allow the notebook to complete the data exploration, visualizations, and model evaluation.
5. The analysis-ready CSV file will be generated and offered for download.

### Option 2: Local Jupyter Notebook / VS Code

1. Clone or download this repository.
2. Install the required Python libraries listed in `requirements.txt`.
3. Keep `Employee_Attrition_Analysis_Dataset.csv` in the `data/` folder.
4. Open the notebook using Jupyter Notebook, JupyterLab, or VS Code.
5. Run the notebook cells sequentially.

The notebook checks the following common locations for the dataset:

- `data/Employee_Attrition_Analysis_Dataset.csv`
- `../data/Employee_Attrition_Analysis_Dataset.csv`
- `Employee_Attrition_Analysis_Dataset.csv` in the current working directory

If the dataset is stored elsewhere, update the dataset path in the data-loading cell.

## Installation

Install the required libraries using:

```bash
pip install -r requirements.txt
```

A suggested `requirements.txt` is:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
openpyxl
jupyter
```

Google Colab already provides most of these libraries. If a required library is unavailable, install it in a notebook cell using `%pip install package-name`.

## Project Repository

**GitHub Repository:**  
[Add your project GitHub repository link here]

## Project Status

The project includes business understanding, dataset exploration, data cleaning and validation, feature engineering, exploratory data analysis, visualizations, correlation analysis, key findings, and exploratory classification modelling.

The analysis is intended as an academic data analytics project. Further work could include collecting time-stamped historical employee snapshots, defining a clear prediction horizon, and validating models using time-based evaluation before considering any prospective attrition prediction use case.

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

- This project uses synthetic data generated for educational and analytical purposes. It does not represent actual employees or a real organization.
- The proportion of terminated records in the dataset should not automatically be interpreted as an annual attrition rate.
- Group-level differences and correlations indicate associations; they do not establish causation.
- Some missing values may be meaningful, such as a missing termination date for an active employee.
- The dataset does not establish when every employee attribute was recorded. This limits the ability to determine whether all model features would have been available before an employee's termination.
- Machine-learning results are exploratory and should not be used to make or automate decisions about individual employees.
