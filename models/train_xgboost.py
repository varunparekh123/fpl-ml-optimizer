# models/train_xgboost.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

from data.clean_data import clean_player_data

# Step 1: Load and preprocess data
df = clean_player_data()

# Convert string columns to numeric where needed
numeric_cols = ["value_form", "value_season", "points_per_game", "form"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce")

# Feature engineering (same as before)
df["goal_involvement_per_90"] = (df["goals_scored"] + df["assists"]) / (df["minutes"] / 90 + 1e-6)
df["attack_to_defense_ratio"] = (df["goals_scored"] + df["assists"] + df["expected_goals_per_90"]) / (df["clean_sheets_per_90"] + 0.1)
df["value_efficiency"] = df["value_form"] / (df["now_cost"] + 1e-6)
df.fillna(0, inplace=True)

# Define features and target
y = df["event_points"]
feature_cols = [
    "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "bps",
    "now_cost", "points_per_game", "form", "value_form", "value_season",
    "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90",
    "goal_involvement_per_90", "attack_to_defense_ratio", "value_efficiency"
]
X = df[feature_cols]

print("Data ready:", X.shape)

# Step 2: Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train XGBoost model
xgb_model = XGBRegressor(
    n_estimators=200,       # number of trees
    learning_rate=0.1,      # shrinkage factor
    max_depth=4,            # depth of each tree
    subsample=0.8,          # use 80% of data per tree
    colsample_bytree=0.8,   # use 80% of features per tree
    random_state=42
)

xgb_model.fit(X_train, y_train)
print("XGBoost model training complete!")

# Step 4: Evaluate
y_pred = xgb_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")

# Step 5: Feature importance
importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": xgb_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance (XGBoost):")
print(importance_df.head(10))


