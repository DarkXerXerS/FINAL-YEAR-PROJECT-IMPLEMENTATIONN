import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv(
    "kwasu_carbon_emission_dataset_15000.csv"
)

print("Dataset Shape:", df.shape)

# =====================================================
# DROP DATE COLUMN
# =====================================================

if "Date" in df.columns:
    df = df.drop(columns=["Date"])

# =====================================================
# FEATURES AND TARGET
# =====================================================

X = df.drop("Carbon_Emission", axis=1)
y = df["Carbon_Emission"]

feature_names = X.columns.tolist()

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# =====================================================
# FEATURE SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# MODELS
# =====================================================

models = {
    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42
        ),

    "XGBoost":
        XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
}

# =====================================================
# TRAINING
# =====================================================

results = []

best_model = None
best_score = -999

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "Linear Regression":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)

    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append([name, mae, rmse, r2])

    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")

    if r2 > best_score:
        best_score = r2
        best_model = model

# =====================================================
# RESULTS TABLE
# =====================================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "MAE",
        "RMSE",
        "R2"
    ]
)

print("\nMODEL COMPARISON")
print(results_df)

# =====================================================
# SAVE BEST MODEL
# =====================================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/best_carbon_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    feature_names,
    "models/feature_names.pkl"
)

print("\nBest Model Saved Successfully")

print(
    f"Best R² Score = {best_score:.4f}"
)