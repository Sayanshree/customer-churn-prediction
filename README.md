# Customer Churn Prediction with Explainable AI

A machine learning pipeline to predict customer churn using XGBoost, with model explanations powered by SHAP and LIME.

## Project Structure

```
.
├── data/
│   └── raw/          # Raw input datasets
├── notebooks/        # Exploratory analysis notebooks
├── src/
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── explainability.py
├── outputs/
│   ├── plots/        # Generated visualizations
│   └── models/       # Saved model artifacts
├── main.py
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Tech Stack

- **Data**: pandas, numpy
- **Modeling**: scikit-learn, xgboost, imbalanced-learn
- **Explainability**: SHAP, LIME
- **Visualization**: matplotlib, seaborn
