"""Clean and merge air quality + weather data into a single dataset."""
import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_csv(filename: str) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, filename)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate numeric gaps, drop rows with too many NaNs."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    num_cols = df.select_dtypes(include=np.number).columns
    df = df.set_index("timestamp")
    df[num_cols] = df[num_cols].interpolate(method="time").ffill().bfill()
    df = df.reset_index()
    return df


def remove_outliers(df: pd.DataFrame, cols: list, z_thresh: float = 4.0) -> pd.DataFrame:
    """Remove extreme outliers using z-score threshold."""
    for col in cols:
        if col in df.columns:
            z = np.abs((df[col] - df[col].mean()) / df[col].std())
            df = df[z < z_thresh]
    return df


def compute_aqi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute AQI from PM2.5 (India CPCB style simplified).
    Assumes column 'pm2_5'. Adjust breakpoints as needed.
    """
    # CPCB PM2.5 breakpoints (24-hr): [0-30, 30-60, 60-90, 90-120, 120-250, 250-380, 380+]
    c_low =  [0,   30,  60,  90,  120, 250, 380]
    c_high = [30,  60,  90,  120, 250, 380, 500]
    i_low =  [0,   51,  101, 151, 201, 301, 401]
    i_high = [50,  100, 150, 200, 300, 400, 500]

    def pm25_to_aqi(pm):
        if pd.isna(pm):
            return np.nan
        for cl, ch, il, ih in zip(c_low, c_high, i_low, i_high):
            if cl <= pm <= ch:
                return ((ih - il) / (ch - cl)) * (pm - cl) + il
        return 500.0

    df["aqi"] = df["pm2_5"].apply(pm25_to_aqi)
    return df


def main():
    # Example — assumes you've saved clean CSVs from the notebook
    aq_path = os.path.join(RAW_DIR, "air_quality_history.csv")
    weather_path = os.path.join(RAW_DIR, "weather_history.csv")

    if not (os.path.exists(aq_path) and os.path.exists(weather_path)):
        print("Raw CSVs missing — run data collection first.")
        return

    aq = load_csv("air_quality_history.csv")
    weather = load_csv("weather_history.csv")

    # Merge on timestamp (ensure same resolution — hourly here)
    df = pd.merge_asof(
        aq.sort_values("timestamp"),
        weather.sort_values("timestamp"),
        on="timestamp", direction="nearest",
    )

    df = handle_missing(df)
    df = remove_outliers(df, cols=["pm2_5", "pm10", "no2", "so2", "co", "o3"])
    df = compute_aqi(df)

    out = os.path.join(PROCESSED_DIR, "aqi_merged.csv")
    df.to_csv(out, index=False)
    print(f"Saved: {out}  ({len(df)} rows)")


if __name__ == "__main__":
    main()