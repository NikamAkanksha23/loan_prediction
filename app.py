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
    page_title="SVM Loan Eligibility Predictor",
    page_icon="🏦",
    layout="wide",
)


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at: {path}")
    with open(path, "rb") as file:
        return pickle.load(file)


def main():
    st.title("🏦 SVM Prediction App")
    st.caption("String/text inputs mapped to numeric features for `svm.pkl` (`SVC`).")

    with st.sidebar:
        st.header("Model Details")
        st.markdown(
            """
            - **Estimator:** `SVC` (`kernel='rbf'`)
            - **Classes:** `N`, `Y`
            - **Trained Version:** `scikit-learn 1.6.1`
            """
        )
        st.divider()
        st.warning(
            "Categorical dropdowns का numeric मध्ये convert होतात? कारण `svm.pkl` हा raw numeric vectors वर train झालेला `SVC` आहे."
        )

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Failed to load `svm.pkl`: {exc}")
        st.stop()

    feature_names = list(getattr(model, "feature_names_in_", EXPECTED_FEATURES))

    left_col, right_col = st.columns([1.35, 1], gap="large")

    with left_col:
        st.subheader("1. Applicant & Loan Inputs")
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)

            with c1:
                gender_str = st.selectbox("Gender", list(GENDER_MAP.keys()), index=0)
                married_str = st.selectbox("Married", list(MARRIED_MAP.keys()), index=0)
                dependents_str = st.selectbox("Dependents", list(DEPENDENTS_MAP.keys()), index=0)
                education_str = st.selectbox("Education", list(EDUCATION_MAP.keys()), index=0)

            with c2:
                self_emp_str = st.selectbox("Self_Employed", list(SELF_EMPLOYED_MAP.keys()), index=0)
                applicant_income = st.number_input(
                    "ApplicantIncome", min_value=0.0, value=5000.0, step=100.0, format="%.2f"
                )
                coapplicant_income = st.number_input(
                    "CoapplicantIncome", min_value=0.0, value=0.0, step=100.0, format="%.2f"
                )
                loan_amount = st.number_input(
                    "LoanAmount", min_value=0.0, value=120.0, step=10.0, format="%.2f"
                )

            with c3:
                loan_amount_term = st.number_input(
                    "Loan_Amount_Term", min_value=0.0, value=360.0, step=12.0, format="%.2f"
                )
                credit_str = st.selectbox("Credit_History", list(CREDIT_HISTORY_MAP.keys()), index=0)
                property_str = st.selectbox("Property_Area", list(PROPERTY_AREA_MAP.keys()), index=0)

            predict_clicked = st.button("Run Prediction", type="primary", use_container_width=True)

    with right_col:
        st.subheader("2. Prediction Output")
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

            numeric_df = pd.DataFrame(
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

            if predict_clicked or "svm_str_prediction" not in st.session_state:
                pred = model.predict(numeric_df)
                st.session_state["svm_str_prediction"] = str(np.asarray(pred).ravel()[0])

            pred_label = st.session_state["svm_str_prediction"]
            status_text = "Loan Approved (Y)" if pred_label == "Y" else "Loan Not Approved (N)"

            st.metric(label="Prediction Result", value=status_text)
            st.markdown("**Selected Inputs (String View)**")
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            with st.expander("Mapped Numeric Values Sent to Model"):
                st.dataframe(numeric_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
