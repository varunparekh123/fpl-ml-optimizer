# models/train_ridge.py
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

from data.clean_data import clean_player_data

# Step 1: Load data
df = clean_player_data()

# Convert numeric-looking strings to floats
numeric_cols = ["value_form", "value_season", "points_per_game", "form"]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Also ensure 'now_cost' is numeric
df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce")

print("Converted string columns to numeric types")

print("Data loaded:", df.shape)

# Step 2: Feature Engineering

# Create a new "goal involvement rate" per 90 mins
df["goal_involvement_per_90"] = (df["goals_scored"] + df["assists"]) / (df["minutes"] / 90 + 1e-6)

# Ratio of offensive to defensive contribution
df["attack_to_defense_ratio"] = (df["goals_scored"] + df["assists"] + df["expected_goals_per_90"]) / (df["clean_sheets_per_90"] + 0.1)

# Cost efficiency (value per cost unit)
df["value_efficiency"] = df["value_form"] / (df["now_cost"] + 1e-6)

# Fill NaNs (if any)
df.fillna(0, inplace=True)

print("Feature engineering complete! Added 3 new columns.")

# Step 3: Define X (features) and y (target)

y = df["event_points"]

feature_cols = [
    "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "bps",
    "now_cost", "points_per_game", "form", "value_form", "value_season",
    "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90",
    "goal_involvement_per_90", "attack_to_defense_ratio", "value_efficiency"
]

X = df[feature_cols]

print("Feature matrix:", X.shape)

# Step 4: Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Train Ridge Regression
ridge_model = Ridge(alpha=1.0)  # alpha is the regularization strength
ridge_model.fit(X_train_scaled, y_train)

print("\nModel training complete with Ridge Regression!")

# Step 6: Evaluate
y_pred = ridge_model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")

# Step 7: Inspect coefficients
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": ridge_model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nFeature importance (Ridge coefficients):")
print(coef_df)
