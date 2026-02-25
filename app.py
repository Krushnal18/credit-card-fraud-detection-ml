import streamlit as st
import numpy as np 
import pickle

# Page config

st.set_page_config(page_title="Credit Card Fraud Detection", layout="centered")

st.title("Credit Card Fraud Detection System")
st.write(
    " This app predicts whether a credit card transaction is Fraudulent or Normal\n\n"
    "Note: Fraud detection prioritizes catching fraud (high recall),"
    " so false positives are expected."
)

# Load trained model

@st.cache_resource
def load_model():
    return pickle.load(open("fraud_model.pkl", "rb"))

model = load_model()

# User input

st.subheader("Transaction Input")

if st.button("Load Sample Transaction"):
    st.session_state["sample"] = ",".join(["0"] * 30)

input_data = st.text_area(
    "Enter 30 transaction values (comma separated)",
    value=st.session_state.get("sample", ""),
    height=120
)

# -------------------------------
# Threshold selection
# -------------------------------
threshold = st.slider(
    "Fraud Detection Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.caption(
    "Lower threshold → more fraud caught (higher recall), "
    "but more false positives."
)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict"):

    try:
        values = [float(x.strip()) for x in input_data.split(",")]

        if len(values) != 30:
            st.warning("⚠️ Please enter exactly *30 numeric values*.")
        else:
            data = np.array(values).reshape(1, -1)

            prob = model.predict_proba(data)[0][1]
            prediction = 1 if prob > threshold else 0

            st.subheader("Prediction Result")

            st.write("Fraud Probability:")
            st.progress(float(prob))

            if prediction == 1:
                st.error(f"🚨 *Fraudulent Transaction Detected*\n\nProbability: {prob:.2f}")
            else:
                st.success(f"✅ *Normal Transaction*\n\nProbability: {1 - prob:.2f}")

    except Exception as e:
        st.error("❌ Invalid input. Please enter numeric values only.")