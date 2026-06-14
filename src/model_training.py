import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier

PROCESSED_DATA_PATH = "outputs/models/processed_data.pkl"
BEST_MODEL_PATH = "outputs/models/best_model.pkl"
PLOTS_DIR = "outputs/plots"

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False,
    ),
}


def load_processed_data(path: str = PROCESSED_DATA_PATH) -> dict:
    print(f"Loading processed data from {path}")
    data = joblib.load(path)
    print(
        f"  X_train: {data['X_train'].shape}  |  X_test: {data['X_test'].shape}\n"
    )
    return data


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "y_proba": y_proba,
        "y_pred": y_pred,
    }

    print(f"  {'Accuracy':<12} {metrics['accuracy']:.4f}")
    print(f"  {'Precision':<12} {metrics['precision']:.4f}")
    print(f"  {'Recall':<12} {metrics['recall']:.4f}")
    print(f"  {'F1':<12} {metrics['f1']:.4f}")
    print(f"  {'ROC-AUC':<12} {metrics['roc_auc']:.4f}")
    return metrics


def train_and_evaluate(data: dict) -> tuple[dict, dict, str]:
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    results = {}
    trained_models = {}

    print("=" * 60)
    print("Model Training & Evaluation")
    print("=" * 60)

    for name, model in MODELS.items():
        print(f"\n--- {name} ---")
        model.fit(X_train, y_train)
        trained_models[name] = model
        results[name] = evaluate_model(name, model, X_test, y_test)

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    print(f"\nBest model by ROC-AUC: {best_name} ({results[best_name]['roc_auc']:.4f})")

    return results, trained_models, best_name


def plot_confusion_matrix(
    model, X_test, y_test, model_name: str, save_path: str
) -> None:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved confusion matrix to {save_path}")


def plot_roc_curves(results: dict, y_test, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, metrics in results.items():
        fpr, tpr, _ = roc_curve(y_test, metrics["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={metrics['roc_auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — All Models")
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved ROC curves to {save_path}")


def plot_model_comparison(results: dict, save_path: str) -> None:
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    model_names = list(results.keys())

    data = {
        metric: [results[m][metric] for m in model_names]
        for metric in metric_names
    }
    df = pd.DataFrame(data, index=model_names)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(model_names))
    width = 0.15
    palette = sns.color_palette("muted", len(metric_names))

    for i, (metric, color) in enumerate(zip(metric_names, palette)):
        bars = ax.bar(x + i * width, df[metric], width, label=metric.upper(), color=color)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x + width * (len(metric_names) - 1) / 2)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.legend(loc="upper right", fontsize=8)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved model comparison chart to {save_path}")


def save_best_model(model, path: str = BEST_MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"  Saved best model to {path}")


def run_training_pipeline() -> dict:
    data = load_processed_data()

    results, trained_models, best_name = train_and_evaluate(data)

    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("Generating Plots")
    print("=" * 60)

    plot_confusion_matrix(
        trained_models[best_name],
        data["X_test"],
        data["y_test"],
        best_name,
        os.path.join(PLOTS_DIR, "confusion_matrix.png"),
    )

    plot_roc_curves(
        results,
        data["y_test"],
        os.path.join(PLOTS_DIR, "roc_curves.png"),
    )

    plot_model_comparison(
        results,
        os.path.join(PLOTS_DIR, "model_comparison.png"),
    )

    print("\n" + "=" * 60)
    print("Saving Best Model")
    print("=" * 60)
    save_best_model(trained_models[best_name])

    print("\n" + "=" * 60)
    print(f"Training pipeline complete. Best model: {best_name}")
    print("=" * 60)

    return {
        "results": results,
        "trained_models": trained_models,
        "best_model_name": best_name,
        "best_model": trained_models[best_name],
        "data": data,
    }


if __name__ == "__main__":
    run_training_pipeline()
