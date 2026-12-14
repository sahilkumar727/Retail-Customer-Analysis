"""
Retail Customer Count Analysis
The supplied file contains Customers and store-operation fields, but no Sales column.
This project therefore analyses/predicts customer counts; it does NOT claim to forecast revenue.
Run: python retail_customer_analysis.py --data RoS_test.csv
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="RoS_test.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.drop(columns=["unnamed:_0", "id"], errors="ignore").dropna(how="all")
    if "customers" not in df.columns:
        raise ValueError("The supplied dataset must contain a 'Customers' target column.")
    df["customers"] = pd.to_numeric(df["customers"], errors="coerce")
    df = df.dropna(subset=["customers"])
    if len(df) < 20:
        raise ValueError("Not enough valid rows to train a model.")
    if "month" in df.columns:
        monthly = df.groupby("month")["customers"].mean().reindex(range(1, 13))
        Path("outputs").mkdir(exist_ok=True)
        plt.figure(figsize=(10, 5))
        monthly.plot(kind="bar")
        plt.title("Average Customers by Month")
        plt.xlabel("Month"); plt.ylabel("Average customers")
        plt.tight_layout()
        plt.savefig("outputs/average_customers_by_month.png", dpi=160)
    X = df.drop(columns=["customers"]).dropna(axis=1, how="all")
    y = df["customers"]
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    preprocess = ColumnTransformer(transformers)
    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", RandomForestRegressor(n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    pred = np.maximum(model.predict(X_test), 0)
    print(f"Rows used: {len(df):,}")
    print(f"Features used: {len(X.columns)}")
    print(f"MAE: {mean_absolute_error(y_test, pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, pred)):.2f}")
    print(f"R2: {r2_score(y_test, pred):.4f}")
    print("Monthly chart saved to outputs/average_customers_by_month.png" if "month" in df.columns else "No month column; monthly chart skipped.")

if __name__ == "__main__":
    main()
