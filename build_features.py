"""Create lag, rolling, and temporal features from merged AQI data."""
import os
import pandas as pd
import numpy as np

PROCESSED_DIR = os.path.join("data", "processed")


def add_temporal_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    df[ts_col] = pd.to_datetime(df[ts_col])
    df["hour"] = df[ts_col].dt.hour
    df["day"] = df[ts_col].dt.day
    df["month"] = df[ts_col].dt.month
    df["weekday"] = df[ts_col].dt.day_of_week
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["day_of_year"] = df[ts_col].dt.day_of_year
    # Cyclical encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def add_lag_features(df: pd.DataFrame, target: str = "aqi", lags=(1, 3, 6, 12, 24)) -> pd.DataFrame:
    for lag in lags:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str = "aqi", windows=(3, 6, 24)) -> pd.DataFrame:
    for w in windows:
        df[f"{target}_roll_mean_{w}"] = df[target].rolling(w).mean()
        df[f"{target}_roll_std_{w}"] = df[target].rolling(w).std()
    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    if {"wind_speed", "pm2_5"}.issubset(df.columns):
        df["wind_pm25"] = df["wind_speed"] * df["pm2_5"]
    if {"temperature", "humidity"}.issubset(df.columns):
        df["temp_humidity"] = df["temperature"] * df["humidity"]
    return df


def main():
    src = os.path.join(PROCESSED_DIR, "aqi_merged.csv")
    if not os.path.exists(src):
        print("Run src.data.preprocess first.")
        return
    df = pd.read_csv(src, parse_dates=["timestamp"])
    df = add_temporal_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_interaction_features(df)

    df = df.dropna().reset_index(drop=True)
    out = os.path.join(PROCESSED_DIR, "aqi_features.csv")
    df.to_csv(out, index=False)
    print(f"Saved: {out}  ({len(df)} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    main()