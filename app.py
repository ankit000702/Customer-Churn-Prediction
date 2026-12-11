
import streamlit as st
import pandas as pd
import joblib

# Load trained machine learning model
model = joblib.load("best_churn_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Dashboard heading
st.title("📊 Customer Churn Prediction Dashboard")
st.write(
    "Enter customer information below to predict "
    "whether the customer is likely to leave the service."
)

st.divider()

# Customer input form
with st.form("customer_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input(
            "Tenure (Months)", min_value=0, max_value=100,
            value=12
        )
        phone = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        multiple = st.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )
        security = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )
        backup = st.selectbox(
            "Online Backup", ["Yes", "No", "No internet service"]
        )
        device = st.selectbox(
            "Device Protection", ["Yes", "No", "No internet service"]
        )
        support = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )

    with col3:
        tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )
        movies = st.selectbox(
            "Streaming Movies", ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )
        monthly = st.number_input(
            "Monthly Charges", min_value=0.0, value=65.5
        )
        total = st.number_input(
            "Total Charges", min_value=0.0, value=786.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# Prediction
if submitted:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    prediction = int(model.predict(customer)[0])
    probability = float(model.predict_proba(customer)[0][1])
    retention = 1 - probability

    st.divider()
    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction == 1:
            st.error("⚠️ Customer Likely to Churn")
        else:
            st.success("✅ Customer Likely to Stay")

    with col2:
        st.metric("Churn Probability", f"{probability * 100:.2f}%")

    with col3:
        st.metric("Retention Probability", f"{retention * 100:.2f}%")

    st.write("### Churn Probability")
    st.progress(probability)

    if prediction == 1:
        st.warning(
            "Recommendation: Consider contacting this customer "
            "and offering suitable retention benefits."
        )
    else:
        st.info(
            "Recommendation: Continue providing good service "
            "to maintain customer satisfaction."
        )
