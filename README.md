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

## Notes and Limitations

- This project uses synthetic data generated for educational and analytical purposes. It does not represent actual employees or a real organization.
- The proportion of terminated records in the dataset should not automatically be interpreted as an annual attrition rate.
- Group-level differences and correlations indicate associations; they do not establish causation.
- Some missing values may be meaningful, such as a missing termination date for an active employee.
- The dataset does not establish when every employee attribute was recorded. This limits the ability to determine whether all model features would have been available before an employee's termination.
- Machine-learning results are exploratory and should not be used to make or automate decisions about individual employees.
