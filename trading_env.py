"""
trading_env.py — Custom Gymnasium Trading Environment
------------------------------------------------------
State  : last WINDOW_SIZE days of [Open, High, Low, Close, Volume] + [cash, shares_held]
Actions: 0 = Hold, 1 = Buy (all-in), 2 = Sell (all-out)
Reward : change in total portfolio value per step
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


WINDOW_SIZE = 20  # how many past days the agent can "see"


class StockTradingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, initial_balance: float = 10_000.0):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance

        # --- Action space: 0=Hold, 1=Buy, 2=Sell ---
        self.action_space = spaces.Discrete(3)

        # --- Observation space: WINDOW_SIZE rows × 5 OHLCV columns + 2 portfolio features ---
        obs_size = WINDOW_SIZE * 5 + 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = WINDOW_SIZE
        self.cash = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.prev_net_worth = self.initial_balance
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    def step(self, action):
        current_price = self.df.loc[self.current_step, "Close"]

        # Execute action
        if action == 1:  # Buy
            shares_to_buy = self.cash // current_price
            self.shares_held += shares_to_buy
            self.cash -= shares_to_buy * current_price

        elif action == 2:  # Sell
            self.cash += self.shares_held * current_price
            self.shares_held = 0

        # Update net worth
        self.prev_net_worth = self.net_worth
        self.net_worth = self.cash + self.shares_held * current_price

        # Reward = change in portfolio value
        reward = self.net_worth - self.prev_net_worth

        self.current_step += 1
        done = self.current_step >= len(self.df) - 1

        return self._get_obs(), reward, done, False, {"net_worth": self.net_worth}

    # ------------------------------------------------------------------
    def _get_obs(self):
        # OHLCV window — normalise by dividing by the closing price at start of window
        window = self.df.loc[
            self.current_step - WINDOW_SIZE: self.current_step - 1,
            ["Open", "High", "Low", "Close", "Volume"],
        ].values.astype(np.float32)

        # Simple normalisation (avoid div-by-zero)
        scale = window[:, 3].mean() + 1e-8          # mean close over window
        window[:, :4] /= scale                       # price cols
        window[:, 4] /= (window[:, 4].mean() + 1e-8)  # volume col

        portfolio = np.array(
            [self.cash / self.initial_balance,
             self.shares_held * self.df.loc[self.current_step, "Close"] / self.initial_balance],
            dtype=np.float32,
        )
        return np.concatenate([window.flatten(), portfolio])

    # ------------------------------------------------------------------
    def render(self):
        price = self.df.loc[self.current_step, "Close"]
        print(
            f"Step {self.current_step:4d} | Price: ${price:8.2f} | "
            f"Cash: ${self.cash:10.2f} | Shares: {self.shares_held:6.0f} | "
            f"Net Worth: ${self.net_worth:10.2f}"
        )
