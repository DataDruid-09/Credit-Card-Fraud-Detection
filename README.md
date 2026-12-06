# Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

An end-to-end machine learning project that detects fraudulent credit card transactions in a highly imbalanced dataset of **284,807 transactions**, of which only **0.17%** are fraud. The project compares **Logistic Regression** and **Random Forest** classifiers and evaluates them with metrics suited to imbalanced data.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Key Insights](#key-insights)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Problem Statement

Credit card fraud causes major financial losses, but fraudulent transactions are extremely rare compared with genuine ones. A model that labels every transaction as legitimate would score about 99.8% accuracy while catching no fraud at all, so accuracy alone is misleading here.

**Goal:** build a classifier that catches as many fraudulent transactions as possible (high recall) without wrongly blocking too many genuine customers (acceptable precision).

---

## Dataset

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 (0.17%) |
| Features | 30 (`Time`, `Amount`, and anonymized PCA components `V1`–`V28`) |
| Target | `Class` (0 = legitimate, 1 = fraud) |
| Duplicate records removed | 1,081 |

The features `V1`–`V28` are PCA-transformed to protect cardholder confidentiality. Only `Time` and `Amount` are in their original form.

> Source: [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group).

---

## Approach

1. **Data cleaning:** checked for missing values and removed 1,081 duplicate records.
2. **Exploratory data analysis:** examined class distribution, transaction amount distribution, and feature correlations.
3. **Train-test split:** stratified split so the fraud ratio is preserved in both sets (70,932 transactions held out for testing).
4. **Feature scaling:** applied `StandardScaler`.
5. **Handling class imbalance:** applied **Random Under-Sampling** to the training data only.
6. **Modeling:** trained and compared **Logistic Regression** and **Random Forest**.
7. **Evaluation:** confusion matrix, precision, recall, F1-score, accuracy, and ROC-AUC on the unseen test set.

---

## Results

Both models were evaluated on the same held-out test set of 70,932 transactions (118 fraudulent).

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Precision | 3.3% | **58.3%** |
| Recall | **90.7%** | 80.5% |
| F1-score | 0.064 | **0.676** |
| ROC-AUC | 0.974 | **0.978** |
| Accuracy | 95.6% | **99.87%** |
| Frauds caught (out of 118) | 107 | 95 |
| False alarms (legitimate flagged as fraud) | 3,135 | **68** |

**Confusion matrices (test set)**

| | Logistic Regression | Random Forest |
|---|---|---|
| True Negatives | 67,679 | 70,746 |
| False Positives | 3,135 | 68 |
| False Negatives | 11 | 23 |
| True Positives | 107 | 95 |

> **Note:** Logistic Regression was trained on a 1:1 under-sampled set, and Random Forest on a 10:1 (legitimate:fraud) under-sampled set.

---

## Key Insights

- **Accuracy is misleading** on imbalanced data, so the evaluation focuses on precision, recall, F1-score, and ROC-AUC.
- **Logistic Regression** catches slightly more fraud (higher recall) but flags 3,135 genuine transactions as fraud. That would be impractical for a real bank because of the customer friction and manual review cost.
- **Random Forest** gives a far better balance. It cuts false positives by about **98%** (3,135 to 68) while still detecting about **80%** of fraud, with the highest ROC-AUC (0.978).
- The right model choice depends on business cost: a lower decision threshold favors recall, and a higher one favors precision.

---

## Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib
- **Environment:** Jupyter Notebook

---

## Project Structure

```
Credit-Card-Fraud-Detection/
├── Credit_Card_Fraud_Detection.ipynb   # Complete analysis, modeling, and evaluation
├── creditcard_1.csv                    # Dataset
└── README.md
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/DataDruid-09/Credit-Card-Fraud-Detection.git
   cd Credit-Card-Fraud-Detection
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn imbalanced-learn matplotlib jupyter
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook Credit_Card_Fraud_Detection.ipynb
   ```

4. Run all cells from top to bottom.

---

## Future Improvements

- Try **SMOTE** and hybrid sampling instead of only under-sampling
- Tune hyperparameters with `GridSearchCV` / `RandomizedSearchCV`
- Benchmark gradient-boosting models such as **XGBoost** and **LightGBM**
- Add **precision-recall curves** and decision-threshold tuning based on business cost
- Add **feature importance** analysis and model explainability (e.g., SHAP)
- Deploy the model as a REST API or a simple web app

---

## Author

**Shubham Kamble**
Data Analytics and Data Science | AI/ML

- GitHub: [DataDruid-09](https://github.com/DataDruid-09)
- LinkedIn: [shubham1104](https://linkedin.com/in/shubham1104)
- Email: shubham.s.k091104@gmail.com

If you found this project useful, consider giving it a star.
