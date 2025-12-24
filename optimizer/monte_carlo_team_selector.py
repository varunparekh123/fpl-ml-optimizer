# optimizer/monte_carlo_team_selector.py
import numpy as np
import pandas as pd
from itertools import combinations
from xgboost import XGBRegressor
from data.clean_data import clean_player_data

def prepare_data():
    df = clean_player_data()
    # Use the already cleaned position column
    df["position"] = df["position"].fillna("UNK")
    numeric_cols = ["value_form", "value_season", "points_per_game", "form"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["now_cost"] = pd.to_numeric(df["now_cost"], errors="coerce")

    # engineered features
    df["goal_involvement_per_90"] = (df["goals_scored"] + df["assists"]) / (df["minutes"] / 90 + 1e-6)
    df["attack_to_defense_ratio"] = (df["goals_scored"] + df["assists"] + df["expected_goals_per_90"]) / (df["clean_sheets_per_90"] + 0.1)
    df["value_efficiency"] = df["value_form"] / (df["now_cost"] + 1e-6)
    df.fillna(0, inplace=True)

    features = [
        "minutes", "goals_scored", "assists", "clean_sheets", "bonus", "bps",
        "now_cost", "points_per_game", "form", "value_form", "value_season",
        "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90",
        "goal_involvement_per_90", "attack_to_defense_ratio", "value_efficiency"
    ]

    return df, features

def simulate_predictions(df, features, n_simulations=1000, noise_std=0.15):
    model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        random_state=42
    )
    X = df[features]
    y_pred = model.fit(X, df["event_points"]).predict(X)

    # add randomness to reflect uncertainty in performance
    simulations = []
    for _ in range(n_simulations):
        noise = np.random.normal(0, noise_std, size=len(y_pred))
        simulated_points = np.maximum(y_pred + noise, 0)
        simulations.append(simulated_points)
    df["expected_points_sim"] = np.mean(simulations, axis=0)
    return df

def generate_valid_team(df, budget=1000):
    constraints = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
    team = pd.DataFrame()

    for pos, count in constraints.items():
        pool = df[df["position"] == pos]
        sampled = pool.sample(count, replace=False)
        team = pd.concat([team, sampled])

    total_cost = team["now_cost"].sum()
    return team if total_cost <= budget else None


def monte_carlo_team_selection(df, n_teams=2000):
    results = []
    for _ in range(n_teams):
        team = generate_valid_team(df)
        if team is not None:
            pts = team["expected_points_sim"].sum()
            # simulate variability per team
            sim_points = np.random.normal(
                team["expected_points_sim"].sum(),
                team["expected_points_sim"].std(),
                size=100
            )
            mean_pts = np.mean(sim_points)
            std_pts = np.std(sim_points)
            sharpe_like = mean_pts / (std_pts + 1e-6)
            results.append((mean_pts, std_pts, sharpe_like, team))

    # Rank by mean (expected points) and Sharpe-like score
    results.sort(reverse=True, key=lambda x: x[0])
    top_mean = results[:5]
    results.sort(reverse=True, key=lambda x: x[2])
    top_risk_adj = results[:5]
    return top_mean, top_risk_adj


if __name__ == "__main__":
    df, features = prepare_data()
    df = simulate_predictions(df, features)
    top_mean, top_risk_adj = monte_carlo_team_selection(df)

    print("Top 5 Teams by Expected Points:")
    for i, (mean_pts, std_pts, sharpe, team) in enumerate(top_mean, 1):
        print(f"\nTeam {i}: Mean={mean_pts:.2f}, Std={std_pts:.2f}, Sharpe={sharpe:.3f}, Cost={team['now_cost'].sum()/10:.1f} M")
        print(team[["name", "position", "team_name", "now_cost", "expected_points_sim"]])

    print("Top 5 Risk-Adjusted Teams:")
    for i, (mean_pts, std_pts, sharpe, team) in enumerate(top_risk_adj, 1):
        print(f"\nTeam {i}: Mean={mean_pts:.2f}, Std={std_pts:.2f}, Sharpe={sharpe:.3f}, Cost={team['now_cost'].sum()/10:.1f} M")
        print(team[["name", "position", "team_name", "now_cost", "expected_points_sim"]])

