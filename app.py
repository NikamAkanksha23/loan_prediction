import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).with_name("svm.pkl")

EXPECTED_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]

# String -> Numeric mapping (तुमच्या training encoding नुसार तपासा)
GENDER_MAP = {"Male": 1.0, "Female": 0.0}
MARRIED_MAP = {"Yes": 1.0, "No": 0.0}
DEPENDENTS_MAP = {"0": 0.0, "1": 1.0, "2": 2.0, "3+": 3.0}
EDUCATION_MAP = {"Graduate": 1.0, "Not Graduate": 0.0}
SELF_EMPLOYED_MAP = {"No": 0.0, "Yes": 1.0}
CREDIT_HISTORY_MAP = {"Good (1)": 1.0, "Bad (0)": 0.0}
PROPERTY_AREA_MAP = {"Urban": 2.0, "Semiurban": 1.0, "Rural": 0.0}

st.set_page_config(
    page_title="Loan Eligibility Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        .stApp {
            background: linear-gradient(135deg, #061226 0%, #0b1f3a 50%, #102a4c 100%);
            color: #f1f5f9;
        }
        .hero-box {
            text-align: center;
            padding: 1.2rem 1rem 1.6rem 1rem;
            margin-bottom: 1.2rem;
            background: rgba(15, 39, 71, 0.65);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        }
        .hero-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.25rem;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #93c5fd;
            margin: 0;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(13, 33, 62, 0.85);
            border: 1px solid rgba(96, 165, 250, 0.28) !important;
            border-radius: 16px !important;
            padding: 1.2rem !important;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.4);
        }
        label, .stSelectbox label, .stNumberInput label {
            color: #dbeafe !important;
            font-weight: 500 !important;
        }
        div.stButton > button {
            background: linear-gradient(90deg, #1d4ed8 0%, #2563eb 50%, #0284c7 100%);
            color: #ffffff;
            font-weight: 600;
            font-size: 1.05rem;
            border: none;
            border-radius: 12px;
            padding: 0.65rem 1.2rem;
            margin-top: 0.75rem;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.45);
            transition: all 0.2s ease;
        }
        div.stButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 22px rgba(56, 189, 248, 0.55);
        }
        .result-approved {
            background: linear-gradient(135deg, rgba(6, 78, 59, 0.9), rgba(4, 120, 87, 0.85));
            border: 1px solid #34d399;
            border-radius: 14px;
            padding: 1.5rem;
            text-align: center;
            color: #ecfdf5;
            margin-bottom: 1rem;
        }
        .result-rejected {
            background: linear-gradient(135deg, rgba(127, 29, 29, 0.9), rgba(185, 28, 28, 0.85));
            border: 1px solid #f87171;
            border-radius: 14px;
            padding: 1.5rem;
            text-align: center;
            color: #fef2f2;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    with open(path, "rb") as file:
        return pickle.load(file)


def main():
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">🏦 Loan Eligibility Prediction</div>
            <p class="hero-subtitle">Fill in the applicant details below to check loan approval status</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load `svm.pkl`: {exc}")
        st.stop()

    feature_names = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))

    col_input, col_output = st.columns([1.35, 1], gap="large")

    with col_input:
        st.markdown("### 📋 Applicant Details")
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)

            with c1:
                gender_str = st.selectbox("Gender", list(GENDER_MAP.keys()))
                married_str = st.selectbox("Married", list(MARRIED_MAP.keys()))
                dependents_str = st.selectbox("Dependents", list(DEPENDENTS_MAP.keys()))
                education_str = st.selectbox("Education", list(EDUCATION_MAP.keys()))

            with c2:
                self_emp_str = st.selectbox("Self Employed", list(SELF_EMPLOYED_MAP.keys()))
                applicant_income = st.number_input(
                    "Applicant Income", min_value=0.0, value=5000.0, step=100.0
                )
                coapplicant_income = st.number_input(
                    "Coapplicant Income", min_value=0.0, value=0.0, step=100.0
                )
                loan_amount = st.number_input(
                    "Loan Amount", min_value=0.0, value=120.0, step=10.0
                )

            with c3:
                loan_amount_term = st.number_input(
                    "Loan Amount Term", min_value=0.0, value=360.0, step=12.0
                )
                credit_str = st.selectbox("Credit History", list(CREDIT_HISTORY_MAP.keys()))
                property_str = st.selectbox("Property Area", list(PROPERTY_AREA_MAP.keys()))

            predict_btn = st.button("Predict Loan Status", use_container_width=True)

    with col_output:
        st.markdown("### 🎯 Prediction Result")
        with st.container(border=True):
            display_df = pd.DataFrame(
                [[
                    gender_str,
                    married_str,
                    dependents_str,
                    education_str,
                    self_emp_str,
                    applicant_income,
                    coapplicant_income,
                    loan_amount,
                    loan_amount_term,
                    credit_str,
                    property_str,
                ]],
                columns=feature_names,
            )

            model_df = pd.DataFrame(
                [[
                    GENDER_MAP[gender_str],
                    MARRIED_MAP[married_str],
                    DEPENDENTS_MAP[dependents_str],
                    EDUCATION_MAP[education_str],
                    SELF_EMPLOYED_MAP[self_emp_str],
                    applicant_income,
                    coapplicant_income,
                    loan_amount,
                    loan_amount_term,
                    CREDIT_HISTORY_MAP[credit_str],
                    PROPERTY_AREA_MAP[property_str],
                ]],
                columns=feature_names,
            )

            if predict_btn or "prediction" not in st.session_state:
                pred = model.predict(model_df)
                st.session_state["prediction"] = str(np.asarray(pred).ravel()[0])

            result = st.session_state["prediction"]
            if result == "Y":
                st.markdown(
                    """
                    <div class="result-approved">
                        <h2 style="margin:0;">✅ Yes — Loan Approved</h2>
                        <p style="margin:0.4rem 0 0 0; font-size:0.95rem;">
                            Congratulations! The applicant meets the eligibility criteria.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-rejected">
                        <h2 style="margin:0;">❌ No — Loan Not Approved</h2>
                        <p style="margin:0.4rem 0 0 0; font-size:0.95rem;">
                            Sorry, the applicant does not meet the eligibility criteria.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("**Applicant Summary**")
            st.dataframe(display_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
