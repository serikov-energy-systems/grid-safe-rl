"""Train PPO-Lagrangian ('lag') or PPO with a fixed reward penalty ('pen') on the training days.  python scripts/02_train.py lag 0"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from gridrl import env, ppo

ROOT = Path(__file__).resolve().parents[1]


def test_days() -> np.ndarray:
    """The 7th and 21st of every month (24 days) are held out for testing."""
    dates = pd.date_range("2025-01-01", periods=365)
    return np.where(dates.day.isin([7, 21]))[0]


def main(algo: str, seed: int, iters: int = 300) -> None:
    torch.set_num_threads(1)
    d = env.load_data()
    train = np.setdiff1d(np.arange(365), test_days())
    cfg = ppo.Config(iterations=iters, seed=seed, lagrange=(algo == "lag"), penalty=1.0)
    agent, hist = ppo.train(d, train, cfg, log=lambda m: print(algo, seed, m, flush=True))
    out = ROOT / "results" / "models"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(), out / f"{algo}_s{seed}.pt")
    pd.DataFrame(hist).to_csv(ROOT / "results" / f"train_{algo}_s{seed}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 300)
