import pandas as pd
from data.fpl_api import fetch_fpl_data

def clean_player_data():
    """Fetches raw player data and returns a cleaned DataFrame for ML modeling."""
    players, teams = fetch_fpl_data()

    # --- Select relevant features ---
    features = [
        "first_name", "second_name", "team", "element_type", "minutes",
        "goals_scored", "assists", "clean_sheets", "bonus", "bps",
        "now_cost", "points_per_game", "form", "value_form", "value_season",
        "expected_goals_per_90", "expected_assists_per_90", "clean_sheets_per_90",
        "event_points", "ep_next", "chance_of_playing_next_round", "status"
    ]

    df = players[features].copy()

    # --- Combine first + last names ---
    df["name"] = df["first_name"] + " " + df["second_name"]
    df.drop(["first_name", "second_name"], axis=1, inplace=True)

    # --- Replace missing values with 0 (safe baseline) ---
    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].fillna("")

    # --- Convert team ID to team name ---
    team_map = dict(zip(teams["id"], teams["name"]))
    df["team_name"] = df["team"].map(team_map)

    # --- Map position ID to actual names ---
    position_map = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    df["position"] = df["element_type"].map(position_map)

    # --- Keep useful columns ---
    df = df[[
        "name", "team_name", "position", "minutes", "goals_scored", "assists",
        "clean_sheets", "bonus", "bps", "now_cost", "points_per_game", "form",
        "value_form", "value_season", "expected_goals_per_90",
        "expected_assists_per_90", "clean_sheets_per_90", "event_points", "ep_next"
    ]]

    return df

if __name__ == "__main__":
    df = clean_player_data()
    print(df.head(10))
    print("\nDataFrame shape:", df.shape)
