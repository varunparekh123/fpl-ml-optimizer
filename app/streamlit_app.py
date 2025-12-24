import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from optimizer.monte_carlo_team_selector import prepare_data, monte_carlo_team_selection
from optimizer.monte_carlo_team_selector import simulate_predictions

st.set_page_config(page_title="FPL ML Optimizer", layout="wide")

st.title("⚽ Fantasy Premier League Monte Carlo Optimizer")
st.markdown("Predict and optimize your FPL team using **Machine Learning + Monte Carlo Simulation**")

# Sidebar controls
st.sidebar.header("⚙️ Simulation Controls")
budget = st.sidebar.slider("Team Budget (£M)", 80, 100, 100, step=1)
n_teams = st.sidebar.slider("Number of Teams to Simulate", 500, 5000, 2000, step=500)

# Load data + model
st.info("Loading player data and trained model...")
df, features = prepare_data()
df = simulate_predictions(df, features)
top_mean, top_risk_adj = monte_carlo_team_selection(df, n_teams=n_teams)


# Display top teams
st.markdown("### 🏆 Top 5 Teams by **Expected Points**")
cols = st.columns(5)
for i, (mean_pts, std_pts, sharpe, team) in enumerate(top_mean, 1):
    with st.expander(f"**Team {i}** | Pts {mean_pts:.2f} | σ {std_pts:.2f} | Sharpe {sharpe:.2f} | £ {team['now_cost'].sum()/10:.1f} M"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Pts", f"{mean_pts:.2f}", delta_color="normal")
        c2.metric("Std Dev", f"{std_pts:.2f}", delta_color="inverse")
        c3.metric("Sharpe", f"{sharpe:.2f}")
        c4.metric("Cost (£M)", f"{team['now_cost'].sum()/10:.1f}")
        st.dataframe(
            team[["name", "position", "team_name", "now_cost", "expected_points_sim"]]
            .rename(columns={
                "name": "Player",
                "position": "Pos",
                "team_name": "Club",
                "now_cost": "£ (×0.1 M)",
                "expected_points_sim": "Exp Pts"
            }),
            hide_index=True,
            width="stretch",
        )


st.markdown("### ⚖️ Top 5 **Risk-Adjusted Teams**")
for i, (mean_pts, std_pts, sharpe, team) in enumerate(top_risk_adj, 1):
    with st.expander(f"**Team {i}** | Pts {mean_pts:.2f} | σ {std_pts:.2f} | Sharpe {sharpe:.2f} | £ {team['now_cost'].sum()/10:.1f} M"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Pts", f"{mean_pts:.2f}")
        c2.metric("Std Dev", f"{std_pts:.2f}")
        c3.metric("Sharpe", f"{sharpe:.2f}")
        c4.metric("Cost (£M)", f"{team['now_cost'].sum()/10:.1f}")
        st.dataframe(
            team[["name", "position", "team_name", "now_cost", "expected_points_sim"]]
            .rename(columns={
                "name": "Player",
                "position": "Pos",
                "team_name": "Club",
                "now_cost": "£ (×0.1 M)",
                "expected_points_sim": "Exp Pts"
            }),
            hide_index=True,
            width="stretch",
        )


# Visualize distribution of simulated points (for top team)
st.header("📊 Simulation Distribution for Top Team")
if top_mean:
    top_team = top_mean[0][3]
    sim_points = np.random.normal(top_mean[0][0], top_mean[0][1], size=500)
    fig, ax = plt.subplots()
    ax.hist(sim_points, bins=20, color='skyblue', edgecolor='black')
    ax.set_title("Distribution of Simulated Total Points (Top Team)")
    ax.set_xlabel("Total Points")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
