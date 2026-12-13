"""Train an XGBoost model for AQI forecasting."""
import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb

PROCESSED_DIR = os.path.join("data", "processed")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET = "aqi"
DROP_COLS = ["timestamp", TARGET]


def load_data():
    df = pd.read_csv(os.path.join(PROCESSED_DIR, "aqi_features.csv"), parse_dates=["timestamp"])
    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    return df, X, y


def evaluate(y_true, y_pred, name):
    rmse = float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
    mae = float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
    ss_res = np.sum((np.asarray(y_true) - np.asarray(y_pred)) ** 2)
    ss_tot = np.sum((np.asarray(y_true) - np.mean(y_true)) ** 2)
    r2 = 1.0 if ss_tot == 0 else float(1 - ss_res / ss_tot)
    print(f"{name:20s} | RMSE={rmse:7.2f} | MAE={mae:7.2f} | R2={r2:.4f}")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2}


def main():
    df, X, y = load_data()

    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test)
    params = {
        "objective": "reg:squarederror",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "seed": 42,
    }
    model = xgb.train(params, dtrain, num_boost_round=300)
    preds = model.predict(dtest)
    results = [evaluate(y_test, preds, "XGBoost")]
    joblib.dump(model, os.path.join(MODEL_DIR, "XGBoost.pkl"))

    pd.DataFrame(results).to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)
    print("\nModels saved to /models")


if __name__ == "__main__":
    main()