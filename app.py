"""Streamlit dashboard for AQI forecast."""
import os
import sys
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import xgboost as xgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.config import PROCESSED_DIR, MODEL_DIR, TARGET, TIME_COL
from src.evaluation.metrics import aqi_category

st.set_page_config(page_title="AQI Forecast", page_icon="🌫️", layout="wide")
st.title("🌫️ Air Quality Index Forecasting")

FEAT_PATH = os.path.join(PROCESSED_DIR, "aqi_features.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "XGBoost.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(FEAT_PATH, parse_dates=[TIME_COL])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not os.path.exists(FEAT_PATH) or not os.path.exists(MODEL_PATH):
    st.error("Run the pipeline first: preprocess → features → train.")
    st.stop()

df = load_data()
model = load_model()

latest_aqi = df[TARGET].iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Latest AQI", f"{latest_aqi:.1f}", aqi_category(latest_aqi))
c2.metric("24-h Avg", f"{df[TARGET].tail(24).mean():.1f}")
c3.metric("7-day Max", f"{df[TARGET].tail(24*7).max():.1f}")

st.subheader("Next-hour Forecast")
X_last = df.drop(columns=[TIME_COL, TARGET]).iloc[[-1]]
pred = float(model.predict(xgb.DMatrix(X_last))[0])
st.metric("Predicted AQI", f"{pred:.1f}", aqi_category(pred))

st.subheader("AQI — last 30 days")
fig = px.line(df.tail(24 * 30), x=TIME_COL, y=TARGET)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Pollutant breakdown (latest)")
pollutants = [c for c in ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
              if c in df.columns]
if pollutants:
    latest = df.iloc[-1][pollutants].reset_index()
    latest.columns = ["pollutant", "value"]
    st.plotly_chart(
        px.bar(latest, x="pollutant", y="value", title="Latest pollutant levels"),
        use_container_width=True,
    )