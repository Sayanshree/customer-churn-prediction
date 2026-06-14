import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

DATA_PATH = "data/raw/telco_churn.csv"
OUTPUT_PATH = "outputs/models/processed_data.pkl"
NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"


def preprocess_data():
    # --- 1. Load raw data ---
    print("=" * 60)
    print("Step 1: Loading data")
    print("=" * 60)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}\n")

    # --- 2. Clean TotalCharges ---
    # The column sometimes contains blank strings instead of numbers
    print("Step 2: Cleaning 'TotalCharges' column")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_fixed = df["TotalCharges"].isna().sum()
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    print(f"  Converted to numeric; filled {n_fixed} blank/invalid values with 0\n")

    # --- 3. Drop customerID ---
    print("Step 3: Dropping 'customerID' column")
    df = df.drop(columns=["customerID"])
    print(f"  Shape after drop: {df.shape}\n")

    # --- 4. Encode target column ---
    print("Step 4: Encoding target 'Churn' (Yes->1, No->0)")
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    print(f"  Class distribution:\n{df[TARGET_COL].value_counts().to_string()}\n")

    # --- 5. One-hot encode categorical columns ---
    print("Step 5: One-hot encoding categorical columns (drop_first=True)")
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    print(f"  Categorical columns found: {categorical_cols}")
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print(f"  Shape after encoding: {df.shape}\n")

    # --- 6. Scale numerical columns ---
    # Fit scaler here so it can be saved and reused at inference time
    print("Step 6: Scaling numerical columns with StandardScaler")
    scaler = StandardScaler()
    df[NUMERICAL_COLS] = scaler.fit_transform(df[NUMERICAL_COLS])
    print(f"  Scaled columns: {NUMERICAL_COLS}\n")

    # --- 7. Train/test split ---
    print("Step 7: Splitting into train/test (80/20, stratified)")
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  X_train shape: {X_train.shape}  |  X_test shape: {X_test.shape}")
    print(f"  Train class distribution:\n{y_train.value_counts().to_string()}")
    print(f"  Test class distribution:\n{y_test.value_counts().to_string()}\n")

    # --- 8. SMOTE on training data only ---
    # Never apply SMOTE to test data — that would leak synthetic samples into evaluation
    print("Step 8: Applying SMOTE to training data to balance classes")
    print(f"  Before SMOTE — X_train shape: {X_train.shape}")
    print(f"  Before SMOTE — class counts: {dict(y_train.value_counts())}")

    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"  After  SMOTE — X_train shape: {X_train_resampled.shape}")
    print(f"  After  SMOTE — class counts: {dict(pd.Series(y_train_resampled).value_counts())}\n")

    # --- 9. Save processed data ---
    print("Step 9: Saving processed data")
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    result = {
        "X_train": np.array(X_train_resampled),
        "X_test": X_test.values,
        "y_train": np.array(y_train_resampled),
        "y_test": y_test.values,
        "feature_names": list(feature_names),
        "scaler": scaler,
    }
    joblib.dump(result, OUTPUT_PATH)
    print(f"  Saved to {OUTPUT_PATH}\n")

    print("=" * 60)
    print("Preprocessing complete.")
    print(f"  Final training set : {X_train_resampled.shape}")
    print(f"  Final test set     : {X_test.shape}")
    print(f"  Number of features : {len(feature_names)}")
    print("=" * 60)

    return result


if __name__ == "__main__":
    preprocess_data()
