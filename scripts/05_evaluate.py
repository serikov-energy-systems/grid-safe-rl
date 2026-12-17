"""Compare controllers on held-out days (nominal) and on Monte Carlo episodes with disturbances.

Controllers (same action space): ideal (plan with the true future and the true transformer rating), det / stoch / robust MPC,
droop rule, and the trained agents (PPO-Lagrangian, PPO with penalty; three seeds each).
Disturbances unseen in training: load jump on a third of the buses for 3 h, transformer derated to 70% (a stand-in for the loss of
a parallel unit), PV growth of 50%. Metrics per episode: cost (EUR/day, negative = income), steps with a violation, deepest
voltage excursion, computing time per step.
"""
from __future__ import annotations
import sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
from gridrl import env, planners, ppo

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NS = 8                                       # scenarios of the stochastic MPC
_D = None


def data():
    global _D
    if _D is None:
        _D = env.load_data()
    return _D


def specs(n_draws: int) -> list[dict]:
    test = np.where(pd.date_range("2025-01-01", periods=365).day.isin([7, 21]))[0]
    rng = np.random.default_rng(2026)
    out = [dict(day=int(d), seed=int(1000 + d), load_jump=0.0, derate=1.0, growth=1.0, kind="nominal") for d in test]
    for d in test:
        for j in range(n_draws):
            out.append(dict(day=int(d), seed=int(rng.integers(1e6)), load_jump=float(rng.choice([0.0, 0.5])),
                            derate=float(rng.choice([1.0, 0.7])), growth=float(rng.choice([1.0, 1.5])), kind="disturbed"))
    return out


def episode(spec):
    rng = np.random.default_rng(spec["seed"])
    return env.make_episode(data(), spec["day"], rng, load_jump=spec["load_jump"], derate=spec["derate"], pv_growth=spec["growth"])


def run_controller(args):
    method, spec = args
    d = data()
    e = env.Feeder24(d)
    ep = episode(spec)
    rng = np.random.default_rng(spec["seed"] + 7)
    o = e.reset(ep)
    times = []
    for t in range(24):
        t0 = time.perf_counter()
        ratio = e.last["ratio"] if t > 0 else 1.0
        fc = ep.pv_fc.copy(); fc[:, t:] *= ratio
        if method == "ideal":
            a = planners.plan(d, t, e.sigma, ep.pv, ep.load, ep.price, trafo_scale=ep.trafo_derate)
        elif method == "det":
            a = planners.plan(d, t, e.sigma, fc, ep.load_fc, ep.price)
        elif method == "robust":
            a = planners.plan(d, t, e.sigma, fc, ep.load_fc, ep.price, robust=(0.35, 0.6))
        elif method == "stoch":
            sc = np.stack([fc * np.exp(rng.normal(0, 0.25)) * np.exp(rng.normal(0, 0.10, size=(1, 24))) for _ in range(NS)])
            a = planners.plan(d, t, e.sigma, fc, ep.load_fc, ep.price, scenarios=sc)
        elif method == "idle":
            a = np.zeros(2 * env.G)
        elif method == "droop":
            a = planners.droop_action(d, e.last["gvmax"], e.sigma, t, float(ep.pv_fc[:, t].sum()), float(ep.load_fc[:, t].sum()))
        times.append(time.perf_counter() - t0)
        o, r, c, done, info = e.step(a)
    return dict(method=method, **{k: v for k, v in spec.items()}, cost_eur=e.cost_eur, viol_steps=e.violation_steps,
                max_excursion=e.max_over, ms_per_step=1e3 * float(np.mean(times)))


def run_agent(name: str, sp_list):
    torch.set_num_threads(1)
    d = data()
    e = env.Feeder24(d)
    agent = ppo.Agent(e.obs_dim, 2 * env.G)
    agent.load_state_dict(torch.load(RES / "models" / f"{name}.pt"))
    rows = []
    for spec in sp_list:
        ep = episode(spec)
        o = e.reset(ep)
        times = []
        for t in range(24):
            t0 = time.perf_counter()
            a, _ = agent.act(o, deterministic=True)
            times.append(time.perf_counter() - t0)
            o, r, c, done, info = e.step(a)
        rows.append(dict(method=name, **spec, cost_eur=e.cost_eur, viol_steps=e.violation_steps, max_excursion=e.max_over,
                         ms_per_step=1e3 * float(np.mean(times))))
    return rows


def main(n_draws: int = 8, mode: str = "all", methods=("ideal", "det", "robust", "stoch", "droop", "idle")) -> None:
    sp = specs(n_draws)
    if mode in ("all", "controllers"):
        jobs = [(m, s) for m in methods for s in sp]
        t0 = time.time()
        with Pool(6) as pool:
            rows = pool.map(run_controller, jobs, chunksize=2)
        df = pd.DataFrame(rows)
        df.to_csv(RES / "eval_controllers.csv", index=False)
        print("controllers", len(df), "episodes", round(time.time() - t0), "s", flush=True)
    if mode in ("all", "agents"):
        models = sorted(p.stem for p in (RES / "models").glob("*.pt"))
        arows = []
        for m in models:
            arows += run_agent(m, sp)
        pd.DataFrame(arows).to_csv(RES / "eval_agents.csv", index=False)
        print("agents", models)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, sys.argv[2] if len(sys.argv) > 2 else "all")
