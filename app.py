import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(page_title="House Price App", layout="wide")

# -----------------------
# SIDEBAR
# -----------------------
menu = st.sidebar.selectbox(
    "📌 Select an Option",
    ["Area Based Prediction", "BHK Based Prediction"]
)

# -----------------------
# LOAD DATA + MODEL
# -----------------------
df = pd.read_csv("house_data_1000.csv")
model = joblib.load("house_model.pkl")

# -----------------------
# METRICS (VISIBLE AGAIN)
# -----------------------
X = df[["area", "distance", "bhk"]]
y = df["price"]
y_pred = model.predict(X)

st.sidebar.markdown("### 📊 Model Performance")
st.sidebar.write(f"R² Score: {model.score(X, y):.2f}")
st.sidebar.write(f"MSE: {mean_squared_error(y, y_pred):.2f}")
st.sidebar.write(f"MAE: {mean_absolute_error(y, y_pred):.2f}")

# =========================
# AREA BASED PAGE
# =========================
if menu == "Area Based Prediction":

    # ✅ FIXED TITLE
    st.markdown("<h1 style='text-align:center;'>🏠 House Price Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center; color:gray;'>Area Based Prediction</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area (sq ft)", 500, 10000, 1000)

    with col2:
        distance = st.slider("Distance from City (km)", 0, 100, 10)

    avg_bhk = df["bhk"].mean()

    if st.button("Predict Price"):
        price = model.predict([[area, distance, avg_bhk]])[0]
        st.success(f"💰 Estimated Price: ₹ {price:.2f} Lakhs")

    # -------- GRAPH --------
    st.subheader("📊 Price Trend")

    fig, ax = plt.subplots(figsize=(5,3))
    ax.scatter(df["area"], df["price"], alpha=0.3)

    area_range = np.linspace(df["area"].min(), df["area"].max(), 100)

    preds = model.predict(
        np.column_stack((area_range,
                         np.full(100, distance),
                         np.full(100, avg_bhk)))
    )

    ax.plot(area_range, preds, color='red', linewidth=2)
    ax.set_xlabel("Area")
    ax.set_ylabel("Price")

    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.pyplot(fig)

# =========================
# BHK BASED PAGE
# =========================
elif menu == "BHK Based Prediction":

    # ✅ FIXED TITLE
    st.markdown("<h1 style='text-align:center;'>🏠 House Price Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center; color:gray;'>BHK Based Prediction</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        distance = st.slider("Distance from City (km)", 0, 100, 10)

    with col2:
        bhk = st.selectbox("BHK", [1,2,3,4,5])

    avg_area = df["area"].mean()

    if st.button("Predict"):
        price = model.predict([[avg_area, distance, bhk]])[0]
        st.success(f"💰 Price for {bhk} BHK: ₹ {price:.2f} Lakhs")

    # -------- GRAPH --------
    st.subheader("📊 Price vs Area")

    fig, ax = plt.subplots(figsize=(5,3))
    ax.scatter(df["area"], df["price"], alpha=0.3)

    area_range = np.linspace(df["area"].min(), df["area"].max(), 100)

    preds = model.predict(
        np.column_stack((area_range,
                         np.full(100, distance),
                         np.full(100, bhk)))
    )

    ax.plot(area_range, preds, color='red', linewidth=2)
    ax.set_xlabel("Area")
    ax.set_ylabel("Price")

    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.pyplot(fig)
