"""
Loan Approval Prediction - Random Forest + Streamlit
Run with:  streamlit run loan_approval_app.py
Requires:  pip install streamlit scikit-learn pandas numpy
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")


# ----------------------------------------------------------------------
# 1. Generate synthetic training data (replace with your own CSV if available)
# ----------------------------------------------------------------------
@st.cache_data
def generate_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Gender": rng.choice([0, 1], n),                      # 0=Female, 1=Male
        "Married": rng.choice([0, 1], n),
        "Dependents": rng.choice([0, 1, 2, 3], n),
        "Education": rng.choice([0, 1], n),                   # 1=Graduate
        "Self_Employed": rng.choice([0, 1], n, p=[0.85, 0.15]),
        "ApplicantIncome": rng.normal(5000, 2500, n).clip(1000, 50000),
        "CoapplicantIncome": rng.exponential(1500, n).clip(0, 20000),
        "LoanAmount": rng.normal(150, 60, n).clip(20, 700),   # in thousands
        "Loan_Amount_Term": rng.choice([120, 180, 240, 300, 360], n, p=[0.05, 0.1, 0.1, 0.05, 0.7]),
        "Credit_History": rng.choice([0, 1], n, p=[0.2, 0.8]),
        "Property_Area": rng.choice([0, 1, 2], n),            # 0=Rural,1=Semiurban,2=Urban
    })

    # Approval rule with noise: credit history + income-to-loan ratio dominate
    total_income = df["ApplicantIncome"] + df["CoapplicantIncome"]
    ratio = total_income / (df["LoanAmount"] * 1000 / df["Loan_Amount_Term"])
    score = (
        3.0 * df["Credit_History"]
        + 1.5 * np.log1p(ratio)
        + 0.3 * df["Education"]
        + 0.2 * df["Married"]
        + 0.2 * (df["Property_Area"] == 1).astype(int)
        + rng.normal(0, 0.8, n)
    )
    df["Loan_Status"] = (score > np.median(score) - 0.3).astype(int)
    return df


# ----------------------------------------------------------------------
# 2. Train model (cached so it trains once per session)
# ----------------------------------------------------------------------
@st.cache_resource
def train_model():
    df = generate_data()
    X = df.drop(columns="Loan_Status")
    y = df["Loan_Status"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc, list(X.columns)


model, test_acc, feature_names = train_model()

# ----------------------------------------------------------------------
# 3. UI
# ----------------------------------------------------------------------
st.title("🏦 Loan Approval Predictor")
st.caption(f"Random Forest model · Test accuracy: {test_acc:.1%}")

with st.form("loan_form"):
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", [0, 1, 2, 3])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with col2:
        applicant_income = st.number_input("Applicant Income (monthly)", 1000, 50000, 5000, step=500)
        coapplicant_income = st.number_input("Coapplicant Income (monthly)", 0, 20000, 0, step=500)
        loan_amount = st.number_input("Loan Amount (in thousands)", 20, 700, 150, step=10)
        loan_term = st.selectbox("Loan Term (months)", [120, 180, 240, 300, 360], index=4)
        credit_history = st.selectbox("Credit History", ["Good (1)", "Bad (0)"])

    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "Gender": 1 if gender == "Male" else 0,
        "Married": 1 if married == "Yes" else 0,
        "Dependents": dependents,
        "Education": 1 if education == "Graduate" else 0,
        "Self_Employed": 1 if self_employed == "Yes" else 0,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": 1 if credit_history.startswith("Good") else 0,
        "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2}[property_area],
    }])[feature_names]

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.success(f"✅ Loan Approved — approval probability: {proba:.1%}")
    else:
        st.error(f"❌ Loan Rejected — approval probability: {proba:.1%}")

    st.progress(float(proba))

    # Feature importance
    st.subheader("Feature Importance")
    imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)
    st.bar_chart(imp.set_index("Feature"))

st.divider()
st.caption("⚠️ Trained on synthetic data for demo purposes. Replace generate_data() "
           "with pd.read_csv('your_loan_data.csv') for real use.")
