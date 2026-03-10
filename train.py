"""
train.py — Train a PPO agent on the stock trading environment
-------------------------------------------------------------
Usage:
    python train.py

Output:
    models/ppo_trading_agent.zip   (saved model)
"""

import pandas as pd
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from trading_env import StockTradingEnv

# ── Config ─────────────────────────────────────────────────────────────────
TICKER      = "AAPL"
TOTAL_STEPS = 500_000      # increase to 1_000_000 for better results
N_ENVS      = 4            # parallel envs (uses your CPU cores)
MODEL_DIR   = Path("models")
# ───────────────────────────────────────────────────────────────────────────


def make_env(csv_path: str):
    """Factory function — required by make_vec_env."""
    def _init():
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        return StockTradingEnv(df)
    return _init


def train():
    MODEL_DIR.mkdir(exist_ok=True)
    train_csv = f"data/{TICKER}_train.csv"
    eval_csv  = f"data/{TICKER}_test.csv"

    print("Creating vectorised training environments...")
    train_env = make_vec_env(make_env(train_csv), n_envs=N_ENVS)

    # Single env for evaluation (not vectorised)
    eval_df  = pd.read_csv(eval_csv, index_col=0, parse_dates=True)
    eval_env = StockTradingEnv(eval_df)

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(MODEL_DIR),
        log_path="logs/",
        eval_freq=max(10_000 // N_ENVS, 1),
        deterministic=True,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=str(MODEL_DIR),
        name_prefix="ppo_checkpoint",
    )

    print("Initialising PPO model...")
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log="logs/tensorboard/",
        device="auto",   # uses your GPU automatically
    )

    print(f"Training for {TOTAL_STEPS:,} steps...")
    model.learn(
        total_timesteps=TOTAL_STEPS,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )

    save_path = MODEL_DIR / "ppo_trading_agent"
    model.save(str(save_path))
    print(f"\nModel saved to {save_path}.zip")


if __name__ == "__main__":
    train()
