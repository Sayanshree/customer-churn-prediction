import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

# ── Constants ──────────────────────────────────────────────────────────────────

NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
MODEL_PATH = "outputs/models/best_model.pkl"
DATA_PATH = "outputs/models/processed_data.pkl"

MODEL_DISPLAY_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "XGBClassifier": "XGBoost Classifier",
    "RandomForestClassifier": "Random Forest Classifier",
    "GradientBoostingClassifier": "Gradient Boosting Classifier",
    "SVC": "Support Vector Classifier",
}

FEATURE_LABELS = {
    "Contract_Month-to-month": "Month-to-month contract",
    "Contract_One year": "One-year contract",
    "Contract_Two year": "Two-year contract",
    "tenure": "Customer tenure",
    "MonthlyCharges": "Monthly bill amount",
    "TotalCharges": "Total charges paid",
    "InternetService_Fiber optic": "Fiber optic internet",
    "InternetService_No": "No internet service",
    "OnlineSecurity_No": "No online security add-on",
    "OnlineSecurity_No internet service": "No internet (security N/A)",
    "OnlineSecurity_Yes": "Online security add-on",
    "TechSupport_No": "No tech support add-on",
    "TechSupport_No internet service": "No internet (tech support N/A)",
    "TechSupport_Yes": "Tech support add-on",
    "PaymentMethod_Electronic check": "Electronic check payment",
    "PaymentMethod_Mailed check": "Mailed check payment",
    "PaymentMethod_Credit card (automatic)": "Credit card (auto) payment",
    "PaperlessBilling_Yes": "Paperless billing enrolled",
    "SeniorCitizen": "Senior citizen status",
    "Partner_Yes": "Has a partner",
    "Dependents_Yes": "Has dependents",
    "MultipleLines_Yes": "Multiple phone lines",
    "MultipleLines_No phone service": "No phone service",
    "OnlineBackup_Yes": "Online backup add-on",
    "DeviceProtection_Yes": "Device protection add-on",
    "StreamingTV_Yes": "Streaming TV add-on",
    "StreamingMovies_Yes": "Streaming movies add-on",
    "PhoneService_Yes": "Phone service",
    "gender_Male": "Male customer",
}

FEATURE_RECOMMENDATIONS: dict = {
    "Contract_Month-to-month": "Consider offering a discounted annual or two-year plan to lock in retention.",
    "Contract_Two year": "Two-year contract is a strong loyalty anchor — no urgent action needed.",
    "Contract_One year": "One-year contract provides good retention — flag this customer at renewal.",
    "tenure": {
        "positive": "Long tenure is a loyalty signal — reward this customer with a VIP benefit.",
        "negative": "Short tenure increases churn risk — enroll in an early-engagement program.",
    },
    "MonthlyCharges": {
        "positive": "High monthly charges increase churn risk — explore a bundle discount.",
        "negative": "Low charges are a retention positive — cost is not a concern here.",
    },
    "TotalCharges": {
        "positive": "High total spend indicates a long relationship — offer a loyalty reward.",
        "negative": "Low total spend suggests early lifecycle stage — focus on onboarding value.",
    },
    "InternetService_Fiber optic": "Fiber users churn more — verify service quality and competitive pricing.",
    "OnlineSecurity_No": "Lack of security add-on drives churn — offer a free trial of Online Security.",
    "TechSupport_No": "No tech support increases churn — proactively offer a support package.",
    "PaymentMethod_Electronic check": "Electronic check payers churn more — encourage auto-pay enrollment.",
    "PaperlessBilling_Yes": "Paperless billing correlates with higher churn — ensure billing clarity.",
    "SeniorCitizen": "Senior customers may need extra support — consider a simplified plan or helpline.",
}

_DEFAULT_REC = "Review this customer's account and consider a personalised retention offer."

_REF_ROW: dict = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 0.0,
    "PhoneService": "No",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 0.0,
    "TotalCharges": 0.0,
}

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
)

# ── Cached loaders ─────────────────────────────────────────────────────────────

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    data = joblib.load(DATA_PATH)
    return model, data


@st.cache_resource
def build_explainer(_model, _X_train: np.ndarray):
    if isinstance(_model, (RandomForestClassifier, XGBClassifier)):
        return shap.TreeExplainer(_model)
    if isinstance(_model, LogisticRegression):
        return shap.LinearExplainer(_model, _X_train)
    background = shap.kmeans(_X_train, 50)
    return shap.KernelExplainer(_model.predict_proba, background)

# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess_input(raw: dict, feature_names: list, scaler) -> pd.DataFrame:
    """One-hot encode and scale a raw input dict to match the training schema."""
    df = pd.concat(
        [pd.DataFrame([raw]), pd.DataFrame([_REF_ROW])],
        ignore_index=True,
    )
    df = pd.get_dummies(df, drop_first=True)
    df = df.iloc[[0]].reindex(columns=feature_names, fill_value=0).astype(float)
    df[NUMERICAL_COLS] = scaler.transform(df[NUMERICAL_COLS])
    return df

# ── SHAP helpers ───────────────────────────────────────────────────────────────

def _to_single_explanation(
    sv, explainer, X_arr: np.ndarray, feature_names: list
) -> shap.Explanation:
    """Normalise SHAP output (various formats) to a single-instance Explanation
    with explicit feature_names so the waterfall plot labels are correct."""
    if isinstance(sv, np.ndarray):
        vals = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        base = explainer.expected_value
        base = float(base[1]) if hasattr(base, "__len__") else float(base)
        return shap.Explanation(
            values=vals,
            base_values=base,
            data=X_arr[0],
            feature_names=feature_names,
        )

    if isinstance(sv, list):
        sv = sv[1]

    sv0 = sv[0]
    if sv0.values.ndim == 2:
        base = sv0.base_values
        base = (
            float(base[1])
            if hasattr(base, "__len__") and len(base) > 1
            else float(base)
        )
        return shap.Explanation(
            values=sv0.values[:, 1],
            base_values=base,
            data=sv0.data,
            feature_names=feature_names,
        )

    # Always rebuild with explicit feature_names to guarantee waterfall labels.
    base = sv0.base_values
    base_scalar = (
        float(base[1])
        if hasattr(base, "__len__") and len(base) > 1
        else float(base)
    )
    return shap.Explanation(
        values=sv0.values,
        base_values=base_scalar,
        data=sv0.data,
        feature_names=feature_names,
    )


def shap_waterfall_fig(
    explainer, X_input: pd.DataFrame, feature_names: list
) -> tuple[plt.Figure, shap.Explanation]:
    """Return (waterfall figure, single-instance Explanation) for downstream use."""
    X_arr = X_input.values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sv = explainer(X_arr)

    sv0 = _to_single_explanation(sv, explainer, X_arr, feature_names)

    shap.waterfall_plot(sv0, max_display=15, show=False)
    fig = plt.gcf()
    fig.set_size_inches(10, 7)
    plt.tight_layout()
    return fig, sv0


def get_top_drivers(explanation: shap.Explanation, n: int = 3) -> list[dict]:
    """Return the top n SHAP drivers sorted by absolute contribution."""
    vals = np.array(explanation.values)
    feat_names = list(explanation.feature_names)
    total_abs = np.sum(np.abs(vals)) + 1e-9

    indices = np.argsort(np.abs(vals))[::-1][:n]
    drivers = []
    for rank, idx in enumerate(indices, start=1):
        shap_val = float(vals[idx])
        feat_raw = feat_names[idx]
        label = FEATURE_LABELS.get(feat_raw, feat_raw.replace("_", " ").title())
        direction = "positive" if shap_val > 0 else "negative"
        direction_word = "increases" if shap_val > 0 else "reduces"
        impact_pct = abs(shap_val) / total_abs * 100

        rec_entry = FEATURE_RECOMMENDATIONS.get(feat_raw, _DEFAULT_REC)
        recommendation = (
            rec_entry.get(direction, _DEFAULT_REC)
            if isinstance(rec_entry, dict)
            else rec_entry
        )

        drivers.append(
            {
                "rank": rank,
                "feature": feat_raw,
                "label": label,
                "shap_value": shap_val,
                "direction": direction,
                "direction_word": direction_word,
                "impact_pct": impact_pct,
                "recommendation": recommendation,
            }
        )
    return drivers

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Customer Profile")
    st.markdown("---")

    st.markdown("**Demographics**")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox(
        "Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])

    st.markdown("**Phone & Internet**")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.markdown("**Account**")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    st.markdown("**Usage**")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
    total_charges = st.slider("Total Charges ($)", 0.0, 8700.0, 1500.0, step=10.0)

    st.markdown("---")
    predict_btn = st.button("Predict Churn", use_container_width=True, type="primary")

# ── Header ─────────────────────────────────────────────────────────────────────

st.title("Customer Churn Predictor")
st.markdown(
    "Predict whether a telecom customer is likely to churn based on their "
    "account and service profile. Configure the **Customer Profile** in the sidebar "
    "and click **Predict Churn** to see the result and a SHAP explanation."
)
st.divider()

# ── Landing state ──────────────────────────────────────────────────────────────

if not predict_btn:
    col1, col2, col3 = st.columns(3)
    col1.info("**Step 1 — Fill profile**  \nSet all customer attributes in the sidebar.")
    col2.info("**Step 2 — Predict**  \nThe best-trained model scores the customer.")
    col3.info("**Step 3 — Interpret**  \nSHAP shows which features drove the prediction.")
    st.stop()

# ── Load model & data ──────────────────────────────────────────────────────────

try:
    model, data = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found. Run the training pipeline first:\n"
        "```\npython main.py\n```"
    )
    st.stop()

feature_names: list[str] = list(data["feature_names"])
scaler = data["scaler"]
X_train_arr = data["X_train"]
model_display_name = MODEL_DISPLAY_NAMES.get(type(model).__name__, type(model).__name__)

# ── Preprocess & predict ───────────────────────────────────────────────────────

raw_input = {
    "gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": float(tenure),
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

X_input = preprocess_input(raw_input, feature_names, scaler)
prob = float(model.predict_proba(X_input)[0, 1])
is_high_risk = prob >= 0.5

# ── Result banner ──────────────────────────────────────────────────────────────

if is_high_risk:
    label, bg_color, icon = "High Churn Risk", "#c62828", "🔴"
else:
    label, bg_color, icon = "Low Churn Risk", "#2e7d32", "🟢"

col_banner, col_metrics = st.columns([3, 1], gap="large")

with col_banner:
    st.markdown(
        f"""
        <div style="
            background-color:{bg_color};
            padding:32px 40px;
            border-radius:16px;
            text-align:center;
        ">
            <div style="font-size:3rem;line-height:1;">{icon}</div>
            <h1 style="color:white;margin:12px 0 6px;font-size:2.2rem;">{label}</h1>
            <p style="color:rgba(255,255,255,0.92);font-size:1.4rem;margin:0;">
                Churn Probability: <strong>{prob * 100:.1f}%</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_metrics:
    st.metric("Churn Probability", f"{prob * 100:.1f}%")
    st.metric("Prediction", "Churn" if is_high_risk else "Retain")
    st.markdown(
        f"<div style='margin-top:8px;'>"
        f"<span style='color:#888;font-size:0.85rem;font-weight:400;'>Model</span><br>"
        f"<strong style='font-size:0.95rem;'>{model_display_name}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

# ── Compute SHAP (single pass, used by both plot and insights) ─────────────────

with st.spinner("Computing SHAP values…"):
    explainer = build_explainer(model, X_train_arr)
    waterfall_fig, shap_explanation = shap_waterfall_fig(explainer, X_input, feature_names)

# ── Customer Risk Profile ──────────────────────────────────────────────────────

st.divider()
st.subheader("Customer Risk Profile")

risk_pct = int(prob * 100)
if prob < 0.33:
    gauge_color, risk_tier = "#2e7d32", "Low Risk"
elif prob < 0.66:
    gauge_color, risk_tier = "#f57c00", "Medium Risk"
else:
    gauge_color, risk_tier = "#c62828", "High Risk"

st.markdown(
    f"""
    <div style="background:#f8f9fa;border:1px solid #e0e0e0;border-radius:12px;padding:20px 28px;margin:8px 0 4px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span style="font-weight:600;font-size:1rem;color:#333;">Churn Probability Gauge</span>
            <span style="font-weight:700;color:{gauge_color};font-size:1.1rem;">{risk_tier} — {risk_pct}%</span>
        </div>
        <div style="background:#e0e0e0;border-radius:6px;height:26px;overflow:hidden;">
            <div style="
                background:linear-gradient(90deg,{gauge_color}99,{gauge_color});
                width:{risk_pct}%;
                height:100%;
                border-radius:6px;
            "></div>
        </div>
        <div style="display:flex;justify-content:space-between;margin-top:6px;color:#999;font-size:0.75rem;">
            <span>0% — No Risk</span>
            <span>50%</span>
            <span>100% — Certain Churn</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Business Insights ──────────────────────────────────────────────────────────

st.divider()
st.subheader("Business Insights")
st.caption("Top 3 factors driving this prediction with recommended retention actions.")

top_drivers = get_top_drivers(shap_explanation, n=3)

for driver in top_drivers:
    arrow = "▲" if driver["direction"] == "positive" else "▼"
    arrow_color = "#c62828" if driver["direction"] == "positive" else "#2e7d32"
    impact_str = f"{driver['impact_pct']:.0f}%"

    st.markdown(
        f"""
        <div style="
            background:#fff;
            border:1px solid #e8e8e8;
            border-left:5px solid {arrow_color};
            border-radius:8px;
            padding:16px 20px;
            margin-bottom:12px;
            box-shadow:0 1px 3px rgba(0,0,0,0.04);
        ">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;">
                <div style="flex:1;">
                    <span style="font-size:0.75rem;color:#999;text-transform:uppercase;letter-spacing:0.06em;">
                        Driver #{driver['rank']}
                    </span>
                    <h4 style="margin:4px 0 6px;color:#1a1a1a;font-size:1.05rem;">
                        {driver['label']}
                    </h4>
                    <p style="margin:0 0 8px;color:#444;font-size:0.95rem;">
                        This customer's <strong>{driver['label'].lower()}</strong>
                        <strong style="color:{arrow_color};"> {driver['direction_word']} churn risk
                        by approximately {impact_str}</strong> of the total model signal.
                    </p>
                    <p style="margin:0;color:#555;font-size:0.88rem;background:#f8f8f8;
                              border-radius:6px;padding:8px 12px;">
                        💡 {driver['recommendation']}
                    </p>
                </div>
                <div style="text-align:center;min-width:52px;">
                    <div style="font-size:1.8rem;color:{arrow_color};line-height:1;">{arrow}</div>
                    <div style="font-size:0.9rem;font-weight:700;color:{arrow_color};">{impact_str}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── SHAP waterfall ─────────────────────────────────────────────────────────────

st.divider()
st.subheader("Why this prediction? — SHAP Waterfall")
st.caption(
    "Red bars push the prediction toward churn; blue bars push it away. "
    "The base value is the model's average output across the training set."
)

st.pyplot(waterfall_fig)
plt.close(waterfall_fig)

