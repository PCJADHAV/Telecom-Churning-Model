import streamlit as st
import pickle
import os


st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📊",
    layout="centered"
)


@st.cache_resource
def load_artifacts():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "..", "Model")

    with open(os.path.join(MODEL_DIR, r"C:\Users\Prashant\Desktop\BIA\DS PROJECT\Telecom-Customer-Churn\Model\rf_model.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(os.path.join(MODEL_DIR, r"C:\Users\Prashant\Desktop\BIA\DS PROJECT\Telecom-Customer-Churn\Model\gender_label_encoder.pkl"), "rb") as f:
        gender_le = pickle.load(f)

    with open(os.path.join(MODEL_DIR, r"C:\Users\Prashant\Desktop\BIA\DS PROJECT\Telecom-Customer-Churn\Model\contract_label_encoder.pkl"), "rb") as f:
        contract_le = pickle.load(f)

    with open(os.path.join(MODEL_DIR, r"C:\Users\Prashant\Desktop\BIA\DS PROJECT\Telecom-Customer-Churn\Model\payment_label_encoder.pkl"), "rb") as f:
        payment_le = pickle.load(f)

    return model, gender_le, contract_le, payment_le



model, gender_le, contract_le, payment_le = load_artifacts()



st.title("📊 Telecom Customer Churn Prediction")




st.sidebar.header("🔧 Customer Details")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

contract = st.sidebar.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

payment_method = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

paperless = st.sidebar.radio("Paperless Billing", ["Yes", "No"])

tenure = st.sidebar.number_input(
    "Tenure (Months)", min_value=0, max_value=100, value=12
)

monthly_charges = st.sidebar.number_input(
    "Monthly Charges", min_value=0.0, value=70.0
)

total_charges = st.sidebar.number_input(
    "Total Charges", min_value=0.0, value=1500.0
)


st.divider()

if st.button("🔍 Predict Churn", use_container_width=True):
    try:
        
        gender_enc = gender_le.transform([gender])[0]
        contract_enc = contract_le.transform([contract])[0]
        payment_enc = payment_le.transform([payment_method])[0]
        paperless_enc = 1 if paperless == "Yes" else 0

        features = [[
            tenure,
            paperless_enc,
            monthly_charges,
            total_charges,
            gender_enc,
            contract_enc,
            payment_enc
        ]]

        
        prediction = model.predict(features)[0]
        churn_prob = model.predict_proba(features)[0][1]

        st.subheader("📈 Prediction Result")

        
        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Churn Probability",
                value=f"{churn_prob:.2%}"
            )

        with col2:
            st.metric(
                label="Prediction",
                value="Churn" if prediction == 1 else "No Churn"
            )

        st.divider()

        
        if churn_prob >= 0.7:
            st.error("🚨 High Risk of Churn")
            st.markdown("**Immediate retention action recommended.**")
        elif churn_prob >= 0.4:
            st.warning("⚠️ Medium Risk of Churn")
            st.markdown("**Customer engagement advised.**")
        else:
            st.success("✅ Low Risk of Churn")
            st.markdown("**Customer is likely to stay.**")

    except Exception as e:
        st.error(f"Prediction failed: {e}")


st.divider()

