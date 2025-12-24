import requests
import pandas as pd

def fetch_fpl_data():
    """
    Fetches player data from the official Fantasy Premier League API.
    Returns two pandas DataFrames: one for players and one for teams.
    """
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    response = requests.get(url)

    if response.status_code != 200:
        raise Exception(f"API request failed with status {response.status_code}")

    data = response.json()
    players = pd.DataFrame(data["elements"])
    teams = pd.DataFrame(data["teams"])

    print(f"Number of players: {len(players)}")
    print(f"Columns available: {list(players.columns)[:15]}...")

    return players, teams

if __name__ == "__main__":
    players, teams = fetch_fpl_data()
    print(players.head())
