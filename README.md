# ⚽ Fantasy Premier League ML Optimizer

An interactive **machine learning + Monte Carlo simulation** web app that predicts Fantasy Premier League (FPL) player performance and constructs optimal line-ups under realistic FPL budget and position constraints.

---

## 🚀 Features

- 🔮 Predicts player points using a tuned **XGBoost regression model** (R² ≈ 0.31)
- 🎲 Runs **Monte Carlo simulations** (5 000 + iterations) to model player-performance uncertainty
- ⚙️ Optimizes team selection under **FPL rules** (2 GK · 5 DEF · 5 MID · 3 FWD · ≤ £100 M)
- ⚖️ Ranks teams by both **expected points** and **risk-adjusted Sharpe-like ratios**
- 🧠 Displays interactive results in a **Streamlit dashboard** with metrics, expandable team cards, and histograms

---

## 🧠 Project Architecture

```
fpl_ml_optimizer/
├── app/                         # Streamlit dashboard UI
│   └── streamlit_app.py
├── data/                        # FPL API + cleaning
│   ├── fpl_api.py
│   └── clean_data.py
├── models/                      # Model training + tuning
│   ├── train_model.py
│   ├── train_ridge.py
│   ├── train_xgboost.py
├── optimizer/                   # Monte Carlo + constraints
│   └── monte_carlo_team_selector.py
├── requirements.txt
└── README.md
```

---

## 🧱 Tech Stack

`Python`  •  `Streamlit`  •  `XGBoost`  •  `scikit-learn`  •  `NumPy`  •  `Pandas`  •  `Matplotlib`

---

## 🖥️ Run Locally

```bash
# Clone the repository
git clone https://github.com/varunparekh123/fpl-ml-optimizer.git
cd fpl-ml-optimizer

# (Optional) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Launch Streamlit app
streamlit run app/streamlit_app.py
```

---

## 🌐 Live Demo
[**👉 Launch on Streamlit Cloud**](https://fpl-ml-optimizer.streamlit.app)
*(Add this link once deployed)*

---

## 📊 Example Output

| Team Type | Mean Pts | Std Dev | Sharpe | Cost (£ M) |
|------------|-----------|----------|----------|--------------|
| 🏆 Top Expected | 46.3 | 1.8 | 25.6 | 99.5 |
| ⚖️ Top Risk-Adjusted | 43.2 | 0.9 | 46.8 | 97.8 |

Each optimized line-up lists player names, clubs, positions, costs, and simulated expected points.

---

## 📈 Core Concepts

| Concept | Description |
|----------|--------------|
| **Monte Carlo Simulation** | Samples thousands of performance scenarios to estimate player point distributions. |
| **Sharpe Ratio (Risk-Adjusted Return)** | Balances expected points against variance — adapted from quantitative finance. |
| **Optimization Logic** | Maximizes expected points while enforcing cost and position constraints. |
| **Feature Engineering** | Builds advanced metrics: `value_form`, `expected_goals_per_90`, `clean_sheets_per_90`, etc. |

---

## 💡 Future Improvements

- 🧩 Live API updates for upcoming Gameweeks  
- 🎯 Linear-programming optimizer (`PuLP`) for exact team selection  
- 🧮 Compare multiple ML models (XGBoost vs Ridge vs Random Forest)  
- 🖥️ Enhanced visual analytics and player comparison filters  

---

## 👨‍💻 Author

**Varun Parekh**  
University of Wisconsin–Madison  
🔗 [LinkedIn](https://linkedin.com/in/varunparekh75)  |  [GitHub](https://github.com/varunparekh123)

---

## 📄 License

MIT © Varun Parekh
