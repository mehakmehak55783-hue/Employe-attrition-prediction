import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Employee Attrition Prediction")
st.subheader("Machine Learning Based Employee Attrition and Risk Scoring System")
st.write("Palo Alto Networks | HR Analytics Dashboard")

@st.cache_resource
def load_bundle():
    return joblib.load("Employee_Attrition_Model_Bundle.pkl")

@st.cache_data
def load_reference_data():
    return pd.read_csv("Employee_Attrition_Risk_Scores.csv")

try:
    bundle = load_bundle()
    reference = load_reference_data()
    model = bundle["model"]
    scaler = bundle["scaler"]
    feature_columns = bundle["feature_columns"]
    categorical_columns = bundle["categorical_columns"]
    numerical_columns = bundle["numerical_columns"]
except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.stop()

st.success("Machine learning model loaded successfully!")

st.markdown("---")
st.header("Enter Employee Information")
st.write("Enter employee details below to estimate attrition risk.")

derived_columns = [
    "Income_Experience_Ratio",
    "Promotion_Delay",
    "Engagement_Score",
    "Workload_Stress_Flag"
]

input_data = {}

with st.form("employee_form"):

    st.subheader("Employee Details")

    col1, col2 = st.columns(2)

    for i, column in enumerate(categorical_columns):
        with (col1 if i % 2 == 0 else col2):
            options = sorted(
                reference[column].dropna().astype(str).unique().tolist()
            )
            input_data[column] = st.selectbox(
                column.replace("_", " "),
                options
            )

    st.subheader("Numerical Information")

    numeric_inputs = [
        c for c in numerical_columns
        if c not in derived_columns
    ]

    col1, col2 = st.columns(2)

    for i, column in enumerate(numeric_inputs):
        series = pd.to_numeric(reference[column], errors="coerce").dropna()
        minimum = float(series.min())
        maximum = float(series.max())
        default = float(series.median())

        if minimum == maximum:
            minimum -= 1
            maximum += 1

        with (col1 if i % 2 == 0 else col2):
            if pd.api.types.is_integer_dtype(reference[column]):
                input_data[column] = st.number_input(
                    column.replace("_", " "),
                    min_value=int(np.floor(minimum)),
                    max_value=int(np.ceil(maximum)),
                    value=int(round(default)),
                    step=1
                )
            else:
                input_data[column] = st.number_input(
                    column.replace("_", " "),
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    step=0.1
                )

    submitted = st.form_submit_button(
        "Predict Attrition Risk",
        type="primary"
    )

if submitted:

    # Calculate engineered features automatically
    input_data["Income_Experience_Ratio"] = (
        input_data["MonthlyIncome"] /
        (input_data["TotalWorkingYears"] + 1)
    )

    input_data["Promotion_Delay"] = int(
        input_data["YearsSinceLastPromotion"] >= 5
    )

    input_data["Engagement_Score"] = np.mean([
        input_data["JobInvolvement"],
        input_data["JobSatisfaction"],
        input_data["EnvironmentSatisfaction"]
    ])

    input_data["Workload_Stress_Flag"] = int(
        input_data["OverTime"] == "Yes"
        or input_data["BusinessTravel"] == "Travel_Frequently"
    )

    employee_df = pd.DataFrame([input_data])

    # Encode categorical columns
    encoded_df = pd.get_dummies(
        employee_df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    # Match training feature order
    encoded_df = encoded_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Apply the trained scaler
    scaled_data = scaler.transform(encoded_df)

    # Predict probability
    probability = model.predict_proba(scaled_data)[0][1]
    risk_score = round(probability * 100, 2)

    # Risk classification
    if probability >= 0.50:
        risk_level = "High"
    elif probability >= 0.20:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    prediction = (
        "Likely to Leave"
        if probability >= 0.35
        else "Likely to Stay"
    )

    st.markdown("---")
    st.header("Prediction Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Attrition Probability", f"{risk_score}%")
    c2.metric("Risk Level", risk_level)
    c3.metric("Prediction", prediction)

    st.subheader("Employee Risk Score")
    st.progress(float(probability))

    if risk_level == "High":
        st.error("High Risk: This employee may require attention.")
    elif risk_level == "Medium":
        st.warning("Medium Risk: Monitor employee engagement.")
    else:
        st.success("Low Risk: The predicted attrition risk is relatively low.")

    st.caption(
        "This is a machine-learning estimate, not a certainty "
        "or a basis for making employment decisions."
    )

st.markdown("---")
st.caption("Employee Attrition Prediction System | Machine Learning Project")