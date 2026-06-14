# Customer Churn Prediction with Explainable AI

A production-style machine learning pipeline that predicts whether a telecom customer will churn, benchmarks three classifiers, and explains every prediction with SHAP and LIME. The full pipeline — preprocessing through explainability — runs with a single command.

---

## Problem Statement

Customer churn is one of the most costly problems in subscription-based businesses. Acquiring a new customer can cost five to ten times more than retaining an existing one, making early churn prediction a high-value business priority. This project builds a binary classification pipeline on the IBM Telco Customer Churn dataset, training and comparing three models to identify the strongest predictor, then applying post-hoc explainability techniques to surface the features that drive individual churn decisions — providing actionable insight for retention teams rather than a black-box score.

---

## Dataset

**IBM Telco Customer Churn** — publicly available on Kaggle.

| Property | Detail |
|---|---|
| Source | [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,043 customers |
| Features | 20 (demographics, account info, service subscriptions) |
| Target | `Churn` — Yes / No (binary) |
| Class balance | ~73 % No Churn / ~27 % Churn (imbalanced) |

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle, rename it `telco_churn.csv`, and place it in `data/raw/`.

---

## Methodology

### 1 — Preprocessing (`src/data_preprocessing.py`)

- Parse and coerce `TotalCharges` to numeric; fill blanks with `0`
- Drop the non-predictive `customerID` column
- Encode `Churn` target as `1` (Yes) / `0` (No)
- One-hot encode all categorical features (`drop_first=True`)
- Standardise continuous features (`tenure`, `MonthlyCharges`, `TotalCharges`) with `StandardScaler`
- Stratified 80 / 20 train–test split
- Apply **SMOTE** to the training set only to correct class imbalance

Processed arrays and the fitted scaler are serialised to `outputs/models/processed_data.pkl`.

### 2 — Modelling (`src/model_training.py`)

Three classifiers are trained and evaluated on the held-out test set:

| Model | Key hyperparameters |
|---|---|
| Logistic Regression | `max_iter=1000` |
| Random Forest | `n_estimators=100` |
| XGBoost | `n_estimators=100`, `eval_metric=logloss` |

Metrics reported per model: **Accuracy, Precision, Recall, F1, ROC-AUC**.  
The best model (by ROC-AUC) is saved to `outputs/models/best_model.pkl`.

### 3 — Explainability (`src/explainability.py`)

- **SHAP** — `TreeExplainer` for tree-based models; `KernelExplainer` (k-means background) for others
  - Global summary plot across the full test set
  - Local waterfall plot for the first test sample
- **LIME** — `LimeTabularExplainer` local explanation for the first test sample (top 15 features)

---

## Results

### Model Comparison

All five metrics side-by-side across the three classifiers.

![Model Comparison](outputs/plots/model_comparison.png)

### ROC Curves

AUC scores for all three models on the test set.

![ROC Curves](outputs/plots/roc_curves.png)

### Confusion Matrix — Best Model

Breakdown of true/false positives and negatives for the winning classifier.

![Confusion Matrix](outputs/plots/confusion_matrix.png)

### SHAP Summary Plot

Global feature importance ranked by mean absolute SHAP value, coloured by feature magnitude.

![SHAP Summary](outputs/plots/shap_summary.png)

### SHAP Waterfall — Test Sample 0

How each feature pushes the prediction above or below the base rate for a single customer.

![SHAP Waterfall](outputs/plots/shap_waterfall.png)

### LIME Explanation — Test Sample 0

Local linear approximation showing the features most responsible for this customer's churn prediction.

![LIME Explanation](outputs/plots/lime_explanation.png)

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/Customer_churn_prediction.git
cd Customer_churn_prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download `telco_churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at:

```
data/raw/telco_churn.csv
```

### 4. Run the full pipeline

```bash
python main.py
```

The script runs all three steps in sequence and prints the total wall-clock time on completion. Plots are written to `outputs/plots/` and the best model to `outputs/models/best_model.pkl`.

---

## Tech Stack

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Preprocessing | `scikit-learn` (`StandardScaler`, `train_test_split`) |
| Class imbalance | `imbalanced-learn` (SMOTE) |
| Modelling | `scikit-learn`, `xgboost` |
| Explainability | `shap`, `lime` |
| Visualisation | `matplotlib`, `seaborn` |
| Serialisation | `joblib` |

---

## Folder Structure

```
Customer_churn_prediction/
├── data/
│   └── raw/
│       └── telco_churn.csv          # Raw dataset (not committed)
├── notebooks/                       # Exploratory analysis notebooks
├── outputs/
│   ├── models/
│   │   ├── processed_data.pkl       # Serialised train/test splits + scaler
│   │   └── best_model.pkl           # Best trained classifier
│   └── plots/
│       ├── confusion_matrix.png
│       ├── roc_curves.png
│       ├── model_comparison.png
│       ├── shap_summary.png
│       ├── shap_waterfall.png
│       └── lime_explanation.png
├── src/
│   ├── data_preprocessing.py        # Loading, cleaning, encoding, SMOTE
│   ├── model_training.py            # Training, evaluation, plot generation
│   └── explainability.py            # SHAP and LIME explanations
├── main.py                          # Pipeline entry point
├── requirements.txt
└── CLAUDE.md
```

---

## License

This project is released under the [MIT License](LICENSE).
