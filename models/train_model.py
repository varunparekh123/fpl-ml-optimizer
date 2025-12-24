# models/train_model.py
import pandas as pd
import numpy as np

# Scikit-learn tools for ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Our own module for cleaned FPL data
from data.clean_data import clean_player_data

# Step 1: Load cleaned data
df = clean_player_data()

print("Dataset loaded successfully!")
print(df.head(5))
print("Shape:", df.shape)

# Step 2: Define features (X) and target (y)

# y = what we want to predict
y = df["event_points"]

# X = what we use to predict it
feature_cols = [
    "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "bps",
    "now_cost", "points_per_game", "form", "value_form", "value_season",
    "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90"
]

X = df[feature_cols]

print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)

# Step 3: Split data into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# Step 4: Scale features (important for linear models)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Train the Linear Regression model
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\nModel training complete!")

# Step 6: Evaluate model on test set
y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.3f}")
print(f"R²: {r2:.3f}")

# Step 7: Inspect model coefficients
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nFeature importance (Linear Regression coefficients):")
print(coef_df)
