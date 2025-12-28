import streamlit as st
import numpy as np
import pickle

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ---------------- Load Model ----------------
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# ---------------- Title ----------------
st.markdown(
    "<h1 style='text-align: center;'>🚢 Titanic Survival Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center; color: grey;'>"
    "Enter passenger details to predict survival chances</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- Input Section ----------------
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("🎟 Passenger Class", [1, 2, 3])
    sex = st.selectbox("🧑 Sex", ["Male", "Female"])
    age = st.slider("🎂 Age", 1, 80, 25)
    embarked = st.selectbox("🚢 Port of Embarkation", ["S", "C", "Q"])

with col2:
    sibsp = st.number_input("👨‍👩‍👧 Siblings / Spouse", min_value=0, max_value=8, value=0)
    parch = st.number_input("👶 Parents / Children", min_value=0, max_value=6, value=0)
    fare = st.number_input("💰 Ticket Fare", min_value=0.0, max_value=600.0, value=30.0)

st.markdown("---")

# ---------------- Encoding ----------------
sex_encoded = 0 if sex == "Male" else 1
embarked_encoded = {"S": 0, "C": 1, "Q": 2}[embarked]

input_data = np.array([
    [pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]
])

# ---------------- Predict Button ----------------
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    predict_btn = st.button("🔮 Predict Survival", use_container_width=True)

# ---------------- Prediction Output ----------------
if predict_btn:
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("### 🧠 Prediction Result")

    if prediction == 1:
        st.success(
            f"🎉 **Passenger is likely to SURVIVE**\n\n"
            f"Survival Probability: **{probability*100:.2f}%**"
        )
    else:
        st.error(
            f"❌ **Passenger is NOT likely to survive**\n\n"
            f"Survival Probability: **{probability*100:.2f}%**"
        )

st.markdown("---")

# ---------------- Footer ----------------
st.markdown(
    "<p style='text-align: center; font-size: 12px; color: grey;'>"
    "Built with ❤️ using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)
