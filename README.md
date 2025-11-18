# Cardiovascular Disease Prediction using Optimized Ensemble Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![ML](https://img.shields.io/badge/Machine%20Learning-Ensemble-green)
![Optuna](https://img.shields.io/badge/Tuning-Optuna-orange)

## 📌 Project Overview

This repository contains a robust machine learning pipeline designed to predict the presence of cardiovascular disease (CVD) based on patient clinical data. 

Moving beyond single-model approaches, this framework utilizes **Bayesian Hyperparameter Optimization (Optuna)** to fine-tune three distinct base learners (Random Forest, XGBoost, LightGBM). It then aggregates these models using advanced **Ensemble techniques** (Soft Voting and Stacking) to maximize diagnostic precision and recall.

## 🚀 Key Features

* **Automated Hyperparameter Tuning:** Uses `Optuna` to perform an efficient Bayesian search for optimal model parameters.
* **Advanced Ensembling:**
    * **Soft Voting Classifier:** Averages predicted probabilities from tuned models.
    * **Stacking Classifier:** Uses Logistic Regression as a meta-learner to weigh predictions from base models.
* **Comprehensive EDA:** Includes visualization of feature correlations, target distributions, and key risk factors.
* **Rigorous Evaluation:** Evaluates models on Accuracy, Recall (Sensitivity), Specificity, F1-Score, and ROC-AUC.
* **Visual Reporting:** Automatically generates Confusion Matrices, ROC Curves, and Performance Bar Plots.

## 🛠️ Technologies & Libraries

* **Python**
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`
* **Gradient Boosting:** `xgboost`, `lightgbm`
* **Optimization:** `optuna`

## 📂 Dataset

The project requires a pre-cleaned dataset named `cardio_cleaned_engineered.csv`. 
* **Target Variable:** `cardio` (0: No Disease, 1: Disease).
* **Features:** Includes objective features (Age, BMI), examination results (BP, Cholesterol), and engineered features (e.g., BP Categories).

> **Note:** Ensure this file is placed in the root directory before running the script.

## ⚙️ Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/cardio-prediction-ensemble.git](https://github.com/your-username/cardio-prediction-ensemble.git)
    cd cardio-prediction-ensemble
    ```

2.  **Install dependencies:**
    You can install the required libraries using pip:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm optuna
    ```

## 🏃‍♂️ Usage

Run the main script to execute the full pipeline:

```bash
python main.py
