"""
evaluate.py — Backtest the trained agent and plot portfolio performance
-----------------------------------------------------------------------
Usage:
    python evaluate.py

Output:
    plots/backtest_result.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from stable_baselines3 import PPO

from trading_env import StockTradingEnv

# ── Config ─────────────────────────────────────────────────────────────────
TICKER          = "AAPL"
MODEL_PATH      = "models/best_model.zip"   # EvalCallback saves "best_model"
INITIAL_BALANCE = 10_000.0
# ───────────────────────────────────────────────────────────────────────────


def run_backtest(env: StockTradingEnv, model: PPO):
    """Run one full episode; return list of net-worth values."""
    obs, _ = env.reset()
    net_worths = [env.net_worth]
    actions_log = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(int(action))
        net_worths.append(info["net_worth"])
        actions_log.append(int(action))
        if done or truncated:
            break

    return net_worths, actions_log


def buy_and_hold(df: pd.DataFrame, initial_balance: float):
    """Simple baseline: buy as many shares as possible on day 1, hold forever."""
    from trading_env import WINDOW_SIZE
    start_price = df.iloc[WINDOW_SIZE]["Close"]
    shares = initial_balance // start_price
    cash_left = initial_balance - shares * start_price
    return [cash_left + shares * df.iloc[i]["Close"] for i in range(WINDOW_SIZE, len(df))]

def sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
    excess = returns - risk_free
    return (excess.mean() / (excess.std() + 1e-8)) * np.sqrt(252)


def plot(dates, agent_nw, bah_nw):
    Path("plots").mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{TICKER} — PPO Agent vs Buy-and-Hold", fontsize=15, fontweight="bold")

    # Portfolio value
    ax1.plot(dates, agent_nw, label="PPO Agent", linewidth=2, color="#2196F3")
    ax1.plot(dates, bah_nw,   label="Buy & Hold",  linewidth=2, color="#FF9800", linestyle="--")
    ax1.axhline(INITIAL_BALANCE, color="grey", linestyle=":", linewidth=1, label="Starting capital")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    # Drawdown
    agent_arr = np.array(agent_nw)
    rolling_max = np.maximum.accumulate(agent_arr)
    drawdown = (agent_arr - rolling_max) / (rolling_max + 1e-8) * 100
    ax2.fill_between(dates, drawdown, 0, color="#F44336", alpha=0.4, label="Drawdown %")
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    out = "plots/backtest_result.png"
    plt.savefig(out, dpi=150)
    print(f"Plot saved → {out}")
    plt.show()


def main():
    test_csv = f"data/{TICKER}_test.csv"
    df = pd.read_csv(test_csv, index_col=0, parse_dates=True)

    print(f"Loading model from {MODEL_PATH} ...")
    model = PPO.load(MODEL_PATH)

    env = StockTradingEnv(df)
    agent_nw, actions = run_backtest(env, model)
    bah_nw = buy_and_hold(df, INITIAL_BALANCE)

    # Align lengths
    min_len = min(len(agent_nw), len(bah_nw))
    agent_nw = agent_nw[:min_len]
    bah_nw   = bah_nw[:min_len]

    from trading_env import WINDOW_SIZE
    dates = df.index[WINDOW_SIZE: WINDOW_SIZE + min_len]

    # ── Metrics ────────────────────────────────────────────────────────────
    agent_returns = np.diff(agent_nw) / (np.array(agent_nw[:-1]) + 1e-8)
    bah_returns   = np.diff(bah_nw)   / (np.array(bah_nw[:-1])   + 1e-8)

    print("\n── Backtest Results ──────────────────────────────────────")
    print(f"  Starting capital : ${INITIAL_BALANCE:>10,.2f}")
    print(f"  Agent final value: ${agent_nw[-1]:>10,.2f}  ({(agent_nw[-1]/INITIAL_BALANCE - 1)*100:+.1f}%)")
    print(f"  B&H  final value : ${bah_nw[-1]:>10,.2f}  ({(bah_nw[-1]/INITIAL_BALANCE - 1)*100:+.1f}%)")
    print(f"  Agent Sharpe     : {sharpe(agent_returns):.3f}")
    print(f"  B&H   Sharpe     : {sharpe(bah_returns):.3f}")
    action_names = {0: "Hold", 1: "Buy", 2: "Sell"}
    for a, name in action_names.items():
        pct = actions.count(a) / len(actions) * 100
        print(f"  {name:5s} actions   : {pct:.1f}%")
    print("──────────────────────────────────────────────────────────\n")

    plot(dates, agent_nw, bah_nw)


if __name__ == "__main__":
    main()
