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
