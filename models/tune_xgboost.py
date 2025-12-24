# models/tune_xgboost.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
from data.clean_data import clean_player_data

# Step 1: Load and preprocess data
df = clean_player_data()

# Convert numeric-looking strings
numeric_cols = ["value_form", "value_season", "points_per_game", "form"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce")

# Feature engineering (same as before)
df["goal_involvement_per_90"] = (df["goals_scored"] + df["assists"]) / (df["minutes"] / 90 + 1e-6)
df["attack_to_defense_ratio"] = (df["goals_scored"] + df["assists"] + df["expected_goals_per_90"]) / (df["clean_sheets_per_90"] + 0.1)
df["value_efficiency"] = df["value_form"] / (df["now_cost"] + 1e-6)
df.fillna(0, inplace=True)

y = df["event_points"]
feature_cols = [
    "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "bps",
    "now_cost", "points_per_game", "form", "value_form", "value_season",
    "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90",
    "goal_involvement_per_90", "attack_to_defense_ratio", "value_efficiency"
]
X = df[feature_cols]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Define the parameter grid
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0]
}

# Step 3: Initialize model and grid search
xgb = XGBRegressor(random_state=42)

grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=3,  # 3-fold cross-validation
    scoring="r2",
    verbose=1,
    n_jobs=-1  # use all CPU cores
)

grid_search.fit(X_train, y_train)

print("Grid Search Complete!")
print("Best Parameters:", grid_search.best_params_)
print("Best CV R² Score:", grid_search.best_score_)

# Step 4: Evaluate on test data
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Test RMSE: {rmse:.3f}")
print(f"Test R²: {r2:.3f}")

# Step 5: Feature importance
importance_df = pd.DataFrame({
    "Feature": feature_cols,
    "Importance": best_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance (Tuned XGBoost):")
print(importance_df.head(10))


