import os
import warnings
import joblib
import numpy as np
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

BEST_MODEL_PATH = "outputs/models/best_model.pkl"
PROCESSED_DATA_PATH = "outputs/models/processed_data.pkl"
PLOTS_DIR = "outputs/plots"

_TREE_BASED_TYPES = (RandomForestClassifier, GradientBoostingClassifier, XGBClassifier)


def load_artifacts(
    model_path: str = BEST_MODEL_PATH,
    data_path: str = PROCESSED_DATA_PATH,
) -> tuple:
    print(f"Loading best model from  {model_path}")
    model = joblib.load(model_path)
    print(f"  Model type: {type(model).__name__}")

    print(f"Loading processed data from {data_path}")
    data = joblib.load(data_path)
    print(f"  X_test shape: {data['X_test'].shape}\n")

    return model, data


def _build_shap_explainer(model, X_train: np.ndarray):
    if isinstance(model, _TREE_BASED_TYPES):
        print("  Using TreeExplainer")
        explainer = shap.TreeExplainer(model)
    else:
        print("  Using KernelExplainer (this may take a moment)")
        # Use a small background summary to keep KernelExplainer fast
        background = shap.kmeans(X_train, 50)
        explainer = shap.KernelExplainer(model.predict_proba, background)
    return explainer


def plot_shap_summary(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    save_path: str,
) -> shap.Explanation:
    print("Computing SHAP values for test set …")
    explainer = _build_shap_explainer(model, X_train)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap_values = explainer(X_test)

    # For multi-output explainers (KernelExplainer returns shape [n, f, 2])
    # take the positive-class slice so the summary is always 2-D
    if isinstance(shap_values, np.ndarray):
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        shap_obj = shap.Explanation(
            values=shap_values,
            data=X_test,
            feature_names=feature_names,
        )
    else:
        # TreeExplainer returns an Explanation object; handle binary classifiers
        # that produce a list of two Explanation objects
        if isinstance(shap_values, list):
            shap_obj = shap_values[1]
        else:
            shap_obj = shap_values
            # If the Explanation carries a 3-D values array, slice to class 1
            if shap_obj.values.ndim == 3:
                shap_obj = shap.Explanation(
                    values=shap_obj.values[:, :, 1],
                    base_values=shap_obj.base_values[:, 1]
                    if shap_obj.base_values.ndim == 2
                    else shap_obj.base_values,
                    data=shap_obj.data,
                    feature_names=feature_names,
                )

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_obj, show=False, plot_size=None)
    plt.title("SHAP Summary Plot")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved SHAP summary plot to {save_path}")

    return shap_obj


def plot_shap_waterfall(
    shap_obj: shap.Explanation,
    sample_index: int,
    save_path: str,
) -> None:
    print(f"Generating SHAP waterfall plot for test sample {sample_index} …")
    fig, ax = plt.subplots(figsize=(9, 6))
    shap.waterfall_plot(shap_obj[sample_index], show=False)
    plt.title(f"SHAP Waterfall — Test Sample {sample_index}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved SHAP waterfall plot to {save_path}")


def plot_lime_explanation(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    sample_index: int,
    save_path: str,
) -> None:
    print(f"Generating LIME explanation for test sample {sample_index} …")

    lime_explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No Churn", "Churn"],
        mode="classification",
        random_state=42,
    )

    explanation = lime_explainer.explain_instance(
        data_row=X_test[sample_index],
        predict_fn=model.predict_proba,
        num_features=15,
    )

    fig = explanation.as_pyplot_figure()
    fig.set_size_inches(10, 6)
    fig.suptitle(f"LIME Explanation — Test Sample {sample_index}", y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved LIME explanation to {save_path}")


def run_explainability_pipeline(sample_index: int = 0) -> None:
    model, data = load_artifacts()

    X_train = np.array(data["X_train"])
    X_test = np.array(data["X_test"])
    feature_names = data["feature_names"]

    os.makedirs(PLOTS_DIR, exist_ok=True)

    print("=" * 60)
    print("SHAP Explanations")
    print("=" * 60)

    shap_obj = plot_shap_summary(
        model,
        X_train,
        X_test,
        feature_names,
        os.path.join(PLOTS_DIR, "shap_summary.png"),
    )

    plot_shap_waterfall(
        shap_obj,
        sample_index,
        os.path.join(PLOTS_DIR, "shap_waterfall.png"),
    )

    print("\n" + "=" * 60)
    print("LIME Explanation")
    print("=" * 60)

    plot_lime_explanation(
        model,
        X_train,
        X_test,
        feature_names,
        sample_index,
        os.path.join(PLOTS_DIR, "lime_explanation.png"),
    )

    print("\n" + "=" * 60)
    print("Explainability pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_explainability_pipeline(sample_index=0)
