# 📈 RL Stock Trading Agent — PPO on AAPL

A Reinforcement Learning agent that learns to trade a single stock using Proximal Policy Optimization (PPO).

---

## Project Structure

```
rl_trading_agent/
├── trading_env.py      # Custom Gymnasium environment
├── download_data.py    # Fetch AAPL data from Yahoo Finance
├── train.py            # Train PPO agent
├── evaluate.py         # Backtest + plot results
├── requirements.txt
├── data/               # CSVs saved here after download
├── models/             # Trained model saved here
├── plots/              # Backtest chart saved here
└── logs/               # TensorBoard logs
```

---

## Setup (do this once)

### 1. Create a virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install PyTorch with CUDA (for your GPU)
Go to https://pytorch.org/get-started/locally/ and pick your CUDA version.
Example for CUDA 12.1:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install remaining dependencies
```bash
pip install -r requirements.txt
```

---

## Run the project

### Step 1 — Download data
```bash
python download_data.py
```
Downloads AAPL from 2015–2024. Splits into `data/AAPL_train.csv` and `data/AAPL_test.csv`.

### Step 2 — Train
```bash
python train.py
```
- Trains for 500,000 steps (≈5–10 min on GPU)
- Saves best model to `models/best_model.zip`
- Logs to `logs/tensorboard/`

Watch training live with TensorBoard:
```bash
tensorboard --logdir logs/tensorboard
```

### Step 3 — Evaluate
```bash
python evaluate.py
```
- Runs the trained agent on the held-out 2023–2024 test data
- Prints final return, Sharpe ratio, action breakdown
- Saves chart to `plots/backtest_result.png`

---

## Understanding the environment

| Component    | Details |
|---|---|
| **State**    | Last 20 days of OHLCV prices (normalised) + cash ratio + stock value ratio |
| **Actions**  | 0 = Hold, 1 = Buy all-in, 2 = Sell everything |
| **Reward**   | Change in portfolio value each step |
| **Episode**  | One full pass through the training data |

---

## Ideas to extend this project

- [ ] **Better state**: add RSI, MACD, Bollinger Bands as features
- [ ] **Continuous actions**: use SAC with action = fraction of portfolio to trade
- [ ] **Multi-stock**: trade a portfolio of 5–10 stocks simultaneously
- [ ] **Better reward**: use Sharpe ratio or Sortino ratio instead of raw PnL
- [ ] **Risk management**: penalise drawdowns > 10%
- [ ] **Live trading**: connect to Alpaca paper trading API

---

## Key concepts to read about

- **PPO** — https://spinningup.openai.com/en/latest/algorithms/ppo.html
- **Reward shaping** — why reward design is the hardest part
- **Overfitting in RL** — why your agent might memorise the training data
