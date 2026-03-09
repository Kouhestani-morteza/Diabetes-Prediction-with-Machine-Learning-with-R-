# Diabetes-Prediction-with-Machine-Learning-with-R-
This project develops and evaluates ML models to predict diabetes risk levels using health-related survey data. The objective is to compare different classification algorithms and identify the model that provides the best predictive performance while maintaining interpretability. The project follows a structured machine learning pipeline in R.
# Diabetes Prediction using Machine Learning

## Project Overview

This project builds and evaluates machine learning models to predict diabetes status using health and lifestyle variables from the **CDC Behavioral Risk Factor Surveillance System dataset**.(https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset/data)

The goal is to develop a reliable predictive model while demonstrating a complete machine learning workflow including:

* Data preprocessing
* Exploratory data analysis (EDA)
* Model training and hyperparameter tuning
* Model evaluation
* Model explainability using SHAP values
* Automated reporting

The project uses the **tidymodels ecosystem in R** to ensure a clean and reproducible machine learning pipeline.

---

# Dataset

The dataset contains health indicators and lifestyle variables that may influence diabetes risk.

### Target Variable

`diabetes_012`

| Value | Meaning     |
| ----- | ----------- |
| 0     | No Diabetes |
| 1     | Prediabetes |
| 2     | Diabetes    |

### Example Features

* `bmi` – Body Mass Index
* `age` – Age group category
* `high_bp` – High blood pressure
* `high_chol` – High cholesterol
* `phys_activity` – Physical activity indicator
* `smoker` – Smoking status
* `heart_diseaseor_attack` – History of heart disease

The dataset contains **binary, categorical, and numeric predictors**.

---

# Project Pipeline

The project follows a structured machine learning workflow.

## 1. Data Loading

The dataset is imported using `data.table::fread()` and cleaned using `janitor::clean_names()`.

This ensures:

* consistent column names
* efficient data loading
* compatibility with modeling tools

---

## 2. Exploratory Data Analysis (EDA)

Several visualizations are generated and saved in the `outputs/` directory.

EDA includes:

* Missing value inspection
* Class distribution analysis
* Feature distributions (BMI, Age)
* Relationship between BMI and diabetes status
* Correlation heatmap
* Pairwise feature relationships

These analyses help understand feature behavior and detect potential data issues.

---

## 3. Data Preprocessing

Data preprocessing is implemented using the **recipes package**.

The preprocessing pipeline includes:

* Conversion of categorical predictors to factors
* One-hot encoding of categorical variables
* Feature scaling and centering
* Removal of zero-variance predictors
* Class imbalance handling using SMOTE

An additional engineered feature (`age_group`) was created to improve interpretability.

---

## 4. Train-Test Split

The dataset is split into:

* **80% Training Data**
* **20% Test Data**

Stratified sampling is used to maintain the class distribution across both datasets.

---

## 5. Model Training

Two machine learning models are trained and compared.

### Multinomial Logistic Regression

Regularized logistic regression implemented using the **glmnet engine**.

Tunable parameters:

* `penalty` (regularization strength)
* `mixture` (L1/L2 balance)

This model serves as a **baseline interpretable model**.

---

### Gradient Boosted Trees (XGBoost)

Tree-based gradient boosting implemented using **XGBoost**.

Tunable parameters include:

* number of trees
* learning rate
* tree depth
* minimum node size
* loss reduction
* feature sampling (`mtry`)

XGBoost is known to perform strongly on structured tabular datasets.

---

## 6. Hyperparameter Tuning

Hyperparameter tuning is performed using:

* **3-fold cross-validation**
* **Latin Hypercube parameter sampling**

Models are optimized using **macro-weighted ROC AUC**, which is suitable for multiclass classification.

---

## 7. Model Evaluation

The final models are evaluated on the test dataset using several metrics:

| Metric                   | Description                          |
| ------------------------ | ------------------------------------ |
| Accuracy                 | Overall prediction accuracy          |
| Balanced Accuracy        | Class-balanced accuracy              |
| ROC AUC (macro-weighted) | Multiclass ranking performance       |
| F1 Macro                 | Balance between precision and recall |
| Cohen’s Kappa            | Agreement beyond chance              |
| Log Loss                 | Probability prediction quality       |

Confusion matrices are also generated to visualize classification performance.

---

## 8. Model Explainability

To interpret the final XGBoost model, **SHAP (SHapley Additive Explanations)** values are calculated.

SHAP values measure the contribution of each feature to model predictions.

The project computes:

* SHAP contributions for the test dataset
* Mean absolute SHAP importance
* Top 20 most influential features

This helps identify which variables most strongly influence diabetes predictions.

---

# Project Structure

```
diabetes-ml-project
│
├── data/
│   └── diabetes_012.csv
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   ├── shap/
│   └── models/
│
├── R/
│   ├── 01_load_packages.R
│   ├── 02_data_loading.R
│   ├── 03_eda.R
│   ├── 04_preprocessing.R
│   ├── 05_models.R
│   ├── 06_tuning.R
│   ├── 07_evaluation.R
│   └── 08_shap_analysis.R
│
├── config/
│   └── paths.R
│
├── reports/
│   └── diabetes_report.Rmd
│
├── run_pipeline.R
└── README.md
```

---

# How to Run the Project

1. Clone the repository

```
git clone https://github.com/yourusername/diabetes-ml-project.git
```

2. Open the project in RStudio

3. Run the main pipeline script:

```r
source("run_pipeline.R")
```

This will:

* load the dataset
* run EDA
* train models
* perform hyperparameter tuning
* evaluate performance
* generate SHAP explanations
* produce a final report

---

# Key Results

The **XGBoost model** achieved the strongest predictive performance.

Example performance:

| Model               | ROC AUC | Accuracy |
| ------------------- | ------- | -------- |
| Logistic Regression | ~0.81   | ~0.64    |
| XGBoost             | ~0.82   | ~0.82    |

XGBoost significantly improves classification accuracy compared to the baseline model.

---

# Tools and Libraries

Main R packages used:

* **tidymodels** – modeling framework
* **recipes** – preprocessing pipeline
* **xgboost** – gradient boosting model
* **glmnet** – regularized logistic regression
* **themis** – SMOTE for class balancing
* **yardstick** – model evaluation metrics
* **GGally / ggplot2** – data visualization

---

# Future Improvements

Possible future improvements include:

* additional feature engineering
* testing alternative boosting models
* probability calibration
* automated ML pipelines
* external validation datasets

---

# Author

**Morteza Kouhestani**
Clinical Data analyst

---
