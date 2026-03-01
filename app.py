import streamlit as st
import pandas as pd
from joblib import load

# ======================
# CONFIG
# ======================
st.set_page_config(page_title="Weather Prediction", page_icon="🌦️", layout="wide")

# LOAD MODEL
modelDT = load("model_dt.pkl")

# ======================
# HEADER
# ======================
st.title("🌦️ Weather Prediction Dashboard")
st.caption("Predict weather condition using Machine Learning")

# ======================
# SIDEBAR INPUT
# ======================
st.sidebar.header("Input Parameters")

Temperature_c = st.sidebar.slider("Temperature (°C)", -10.0, 45.0, 25.0)
Humidity = st.sidebar.slider("Humidity", 0.0, 1.0, 0.5)
Wind_Speed_kmh = st.sidebar.slider("Wind Speed (km/h)", 0.0, 60.0, 10.0)
Wind_Bearing_degrees = st.sidebar.slider("Wind Bearing (°)", 0, 360, 180)
Visibility_km = st.sidebar.slider("Visibility (km)", 0.0, 20.0, 10.0)
Pressure_millibars = st.sidebar.slider("Pressure (mb)", 980.0, 1050.0, 1015.0)
Rain = st.sidebar.selectbox("Rain", ["No Rain", "Rain"])

Rain_val = 0 if Rain == "No Rain" else 1

# ======================
# DATAFRAME INPUT
# ======================
data_new = pd.DataFrame([[  
    Temperature_c,
    Humidity,
    Wind_Speed_kmh,
    Wind_Bearing_degrees,
    Visibility_km,
    Pressure_millibars,
    Rain_val
]], columns=[
    "Temperature_c",
    "Humidity",
    "Wind_Speed_kmh",
    "Wind_Bearing_degrees",
    "Visibility_km",
    "Pressure_millibars",
    "Rain"
])

col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Preview")
    st.dataframe(data_new, use_container_width=True)

with col2:
    st.subheader("🔮 Prediction Result")

    if st.button("Predict"):

        with st.spinner("Analyzing weather..."):
            prediction = modelDT.predict(data_new)[0]
            probability = modelDT.predict_proba(data_new).max()

        # icon mapping
        icon = "☀️"
        if "rain" in prediction.lower():
            icon = "🌧️"
        elif "cloud" in prediction.lower():
            icon = "☁️"
        elif "warm" in prediction.lower():
            icon = "🌤️"

        st.markdown(f"## {icon} {prediction}")

        st.progress(probability)
        st.write(f"Confidence: **{probability*100:.2f}%**")