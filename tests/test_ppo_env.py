import json
from pathlib import Path
import numpy as np
import pytest
from gridrl import env, ppo

ROOT = Path(__file__).resolve().parents[1]


def test_power_flow_matches_pandapower_check_stored():
    r = json.loads((ROOT / "results" / "power_flow_check.json").read_text())
    assert r["max_abs_error_pu"] < 1e-4          # produced by scripts/03_check_power_flow.py against pandapower


def test_environment_step_and_constraint_cost():
    d = env.load_data()
    e = env.Feeder24(d)
    ep = env.make_episode(d, 180, np.random.default_rng(0))
    o = e.reset(ep)
    assert o.shape == (e.obs_dim,)
    for t in range(24):
        o, r, c, done, info = e.step(np.zeros(2 * env.G))
    assert done and c >= 0 and np.isfinite(e.cost_eur)


def test_ppo_two_iterations_run_and_update_multiplier():
    d = env.load_data()
    cfg = ppo.Config(iterations=2, episodes=2, epochs=1, lagrange=True, seed=0)
    agent, hist = ppo.train(d, np.arange(5), cfg, log=lambda m: None)
    assert len(hist) == 2 and "lam" in hist[0]
    a, _ = agent.act(np.zeros(env.Feeder24(d).obs_dim), deterministic=True)
    assert a.shape == (2 * env.G,)
