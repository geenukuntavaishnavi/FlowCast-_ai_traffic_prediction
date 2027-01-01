"""FlowCast - interactive traffic prediction demo dashboard."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "traffic_data.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.joblib"
METRICS_PATH = ROOT / "outputs" / "metrics.json"

st.set_page_config(page_title="FlowCast | Smart Traffic Prediction", page_icon="🚦", layout="wide")

st.title("🚦 FlowCast")
st.subheader("AI-Powered Smart Traffic Flow Prediction Platform")
st.caption("A student project demo. Predictions depend on the dataset used to train the model.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run these commands in your project folder: python generate_data.py, then python train.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]

with st.sidebar:
    st.header("Prediction inputs")
    hour = st.slider("Hour of day", 0, 23, 8)
    day = st.selectbox("Day of week", list(range(7)), format_func=lambda x: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][x])
    month = st.slider("Month", 1, 12, 6)
    holiday = st.checkbox("Public holiday", value=False)
    temperature = st.slider("Temperature (°C)", 5.0, 45.0, 27.0, 0.5)
    rain = st.slider("Rainfall (mm)", 0.0, 30.0, 0.0, 0.5)
    predict_button = st.button("Predict traffic", type="primary", use_container_width=True)

input_row = pd.DataFrame([{
    "hour": hour,
    "day_of_week": day,
    "month": month,
    "is_weekend": int(day >= 5),
    "is_holiday": int(holiday),
    "temperature_c": temperature,
    "rain_mm": rain
}])[features]

prediction = float(model.predict(input_row)[0])
prediction = max(0, prediction)
if prediction < 450:
    congestion = "Low"
    travel_factor = 1.0
elif prediction < 850:
    congestion = "Moderate"
    travel_factor = 1.25
else:
    congestion = "High"
    travel_factor = 1.6

# Illustrative estimate only: assumes a fixed 10 km trip and a baseline 40 km/h.
estimated_minutes = (10 / 40) * 60 * travel_factor

c1, c2, c3 = st.columns(3)
c1.metric("Predicted traffic volume", f"{prediction:,.0f}", "vehicles/hour (model estimate)")
c2.metric("Congestion level", congestion)
c3.metric("Estimated 10 km travel time", f"{estimated_minutes:.1f} min")

st.info("Travel time is an illustrative estimate derived from predicted volume, not a separately trained travel-time model.")

st.divider()
st.header("Traffic data overview")
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    left, right = st.columns(2)
    with left:
        st.markdown("**Average traffic volume by hour**")
        hourly = df.groupby("hour", as_index=False)["traffic_volume"].mean()
        st.line_chart(hourly.set_index("hour"))
    with right:
        st.markdown("**Traffic volume distribution**")
        st.bar_chart(df.groupby("day_of_week")["traffic_volume"].mean())
    st.markdown("**Sample records**")
    st.dataframe(df.head(12), use_container_width=True)
    st.caption("The included dataset is synthetic demo data. Replace it with a properly licensed real traffic dataset for real-world claims.")
else:
    st.warning("Dataset file not found. Run python generate_data.py.")

st.divider()
st.header("Model evaluation")
if METRICS_PATH.exists():
    import json
    metrics = json.loads(METRICS_PATH.read_text())
    a, b, c = st.columns(3)
    a.metric("MAE", metrics["mae"])
    b.metric("RMSE", metrics["rmse"])
    c.metric("R² score", metrics["r2"])
    st.caption(f"Training rows: {metrics['training_rows']} | Test rows: {metrics['test_rows']}")
    st.caption(metrics.get("data_note", ""))
else:
    st.warning("Metrics not found. Run python train.py.")

st.divider()
st.markdown("**Project scope:** this version predicts traffic volume and derives a simple congestion category. It does not predict accident risk because no validated accident-label dataset is included.")
