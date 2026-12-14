import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Project Directory
BASE_DIR = Path(__file__).resolve().parent

# Load Model
model = joblib.load(
    BASE_DIR / "models" / "logistic_regression_model.pkl"
)

# Load Preprocessing Objects
encoder = joblib.load(
    BASE_DIR / "models" / "encoder.pkl"
)

scaler = joblib.load(
    BASE_DIR / "models" / "scaler.pkl"
)

# Load Column Information
numerical_cols = joblib.load(
    BASE_DIR / "models" / "numerical_cols.pkl"
)

categorical_cols = joblib.load(
    BASE_DIR / "models" / "categorical_cols.pkl"
)

print("All model files loaded successfully!")


# Application Title
st.title("📊 Customer Churn Prediction")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.write(
    "This ML application predicts customer churn "
    "using Logistic Regression."
)

st.sidebar.subheader("Model Information")
st.sidebar.write("Algorithm: Logistic Regression")
st.sidebar.write("Input Features: 10")
st.sidebar.write("Dataset: Telco Customer Churn")

st.sidebar.info(
    "This application is developed for Machine Learning learning purposes."
)

# Application Description
st.write(
    "This application predicts whether a telecom customer "
    "is likely to leave the service or continue using it."
)

st.divider()

st.subheader("Enter Customer Details")

st.write(
    "Please provide the following information "
    "to predict customer churn."
)

# Numerical Input Features

st.subheader("Customer Information")

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=72,
    value=12
)

monthly_charges = st.number_input(
    "Monthly Charges ($)",
    min_value=0.0,
    max_value=150.0,
    value=70.0,
    step=1.0
)

# Categorical Input Features

st.subheader("Service Information")

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

payment_method = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

partner = st.selectbox(
    "Partner",
    ["Yes", "No"]
)

dependents = st.selectbox(
    "Dependents",
    ["Yes", "No"]
)

# Create Prediction Button

if st.button("Predict Churn"):

    # Create Input DataFrame
    input_data = pd.DataFrame([{
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "Contract": contract,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "PaymentMethod": payment_method,
        "PaperlessBilling": paperless_billing,
        "Partner": partner,
        "Dependents": dependents
    }])

    st.write("Customer Input Data:")
    st.dataframe(input_data)

        # Preprocess Input Data
    input_num = scaler.transform(input_data[numerical_cols])
    input_cat = encoder.transform(input_data[categorical_cols])

    input_final = np.hstack([input_num, input_cat])

        # Make Prediction
    prediction = model.predict(input_final)[0]

    # Get Churn Probability
    probability = model.predict_proba(input_final)[0][1]

    # Display Result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Customer is Likely to Churn ❌")
    else:
        st.success("Customer is Not Likely to Churn ✅")

    st.write(f"Churn Probability: {probability:.2%}")

        # Display Risk Level
    if probability >= 0.7:
        st.warning("Risk Level: High")
    elif probability >= 0.4:
        st.info("Risk Level: Medium")
    else:
        st.success("Risk Level: Low")