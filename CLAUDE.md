# Customer Churn Prediction — Project Context for Claude

## What this project is

A Python ML project for binary classification: predicting whether a customer will churn. The pipeline covers data preprocessing, model training, and post-hoc explainability.

## Key libraries

- **pandas, numpy** — data manipulation
- **scikit-learn** — preprocessing, metrics, pipelines
- **xgboost** — primary classifier
- **imbalanced-learn** — handling class imbalance (SMOTE, etc.)
- **shap** — global and local SHAP explanations
- **lime** — LIME local explanations
- **matplotlib, seaborn** — visualization
- **joblib** — model serialization

## Source layout

- `src/data_preprocessing.py` — loading, cleaning, feature engineering, train/test split
- `src/model_training.py` — model definition, training, evaluation
- `src/explainability.py` — SHAP and LIME explanation generation
- `main.py` — pipeline entry point
- `data/raw/` — place raw CSVs here (gitignored)
- `outputs/models/` — saved `.pkl` / `.json` model files (gitignored)
- `outputs/plots/` — saved figures

## Conventions

- Keep preprocessing, training, and explainability logic separated in their respective `src/` modules.
- Plots are saved to `outputs/plots/`; models to `outputs/models/`.
- Do not commit raw data or trained model files.
