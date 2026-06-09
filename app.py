import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------
# PAGE CONFIG
# -------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# -------------------------
# LOAD FILES
# -------------------------



model = joblib.load("SVM_heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# -------------------------
# TITLE
# -------------------------

st.title("❤️ Heart Disease Prediction System")
st.markdown(
    "Predict the likelihood of heart disease using Machine Learning."
)

# -------------------------
# SIDEBAR
# -------------------------

st.sidebar.header("Patient Information")

age = st.sidebar.slider("Age",18,100,45)

restingBP = st.sidebar.number_input(
    "Resting Blood Pressure",
    min_value=50,
    max_value=250,
    value=120
)

cholesterol = st.sidebar.number_input(
    "Cholesterol",
    min_value=0,
    max_value=700,
    value=200
)

fastingBS = st.sidebar.selectbox(
    "Fasting Blood Sugar",
    [0,1]
)

maxHR = st.sidebar.number_input(
    "Maximum Heart Rate",
    min_value=50,
    max_value=250,
    value=150
)

oldpeak = st.sidebar.number_input(
    "Oldpeak",
    min_value=0.0,
    max_value=10.0,
    value=1.0
)

sex = st.sidebar.selectbox(
    "Sex",
    ["Female","Male"]
)

chest_pain = st.sidebar.selectbox(
    "Chest Pain Type",
    ["ASY","ATA","NAP","TA"]
)

resting_ecg = st.sidebar.selectbox(
    "Resting ECG",
    ["LVH","Normal","ST"]
)

exercise_angina = st.sidebar.selectbox(
    "Exercise Angina",
    ["N","Y"]
)

st_slope = st.sidebar.selectbox(
    "ST Slope",
    ["Down","Flat","Up"]
)

# -------------------------
# CREATE INPUT
# -------------------------

input_data = {
    'Age': age,
    'RestingBP': restingBP,
    'Cholesterol': cholesterol,
    'FastingBS': fastingBS,
    'MaxHR': maxHR,
    'Oldpeak': oldpeak,

    'Sex_M': 1 if sex == "Male" else 0,

    'ChestPainType_ATA': 1 if chest_pain == "ATA" else 0,
    'ChestPainType_NAP': 1 if chest_pain == "NAP" else 0,
    'ChestPainType_TA': 1 if chest_pain == "TA" else 0,

    'RestingECG_Normal': 1 if resting_ecg == "Normal" else 0,
    'RestingECG_ST': 1 if resting_ecg == "ST" else 0,

    'ExerciseAngina_Y': 1 if exercise_angina == "Y" else 0,

    'ST_Slope_Flat': 1 if st_slope == "Flat" else 0,
    'ST_Slope_Up': 1 if st_slope == "Up" else 0
}

input_df = pd.DataFrame([input_data])

input_df = input_df.reindex(columns=columns, fill_value=0)

# -------------------------
# PREDICTION BUTTON
# -------------------------

if st.button("🔍 Predict Heart Disease"):

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    st.divider()

    if prediction == 1:

        st.error(
            "⚠️ High Risk of Heart Disease Detected"
        )

    else:

        st.success(
            "✅ Low Risk of Heart Disease"
        )

# -------------------------
# FOOTER
# -------------------------

st.divider()

st.markdown(
"""
### About Model

- Algorithm: SVM Classifier
- Accuracy: ~87%
- F1 Score: ~89%
- Built with Scikit-Learn and Streamlit

Created by Pratham Naagar 🚀
"""
)