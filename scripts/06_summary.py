"""Aggregate the evaluation: tables with standard errors, regret against the ideal plan, and the figure."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
ORDER = ["ideal", "det", "robust", "stoch", "droop", "idle", "PPO-Lagrangian", "PPO-penalty"]


def main() -> None:
    c = pd.read_csv(RES / "eval_controllers.csv")
    a = pd.read_csv(RES / "eval_agents.csv")
    a["ep"] = a.groupby("method").cumcount()                 # episodes come in the same order for every controller
    c["ep"] = c.groupby("method").cumcount()
    a["seed"] = a.method.str[-1].astype(int)
    a["method"] = np.where(a.method.str.startswith("lag"), "PPO-Lagrangian", "PPO-penalty")
    c["seed"] = -1
    d = pd.concat([c, a], ignore_index=True)
    key = ["ep", "kind"]
    ref = c[c.method == "ideal"].groupby(key).cost_eur.mean().rename("ideal_cost")
    d = d.merge(ref.reset_index(), on=key, how="left")
    d["extra_cost"] = d.cost_eur - d.ideal_cost
    d["violated"] = (d.viol_steps > 0).astype(float)
    rows = []
    for (kind, m), g in d.groupby(["kind", "method"]):
        # agents: average over seeds first, then over episodes; the spread between seeds is reported separately
        per_ep = g.groupby(key).agg(extra=("extra_cost", "mean"), viol=("viol_steps", "mean"), vep=("violated", "mean"),
                                   exc=("max_excursion", "mean"), ms=("ms_per_step", "mean"), cost=("cost_eur", "mean")).reset_index()
        n = len(per_ep)
        r = dict(kind=kind, method=m, episodes=n, cost_eur=per_ep.cost.mean(), extra_cost_vs_ideal=per_ep.extra.mean(),
                 extra_cost_se=per_ep.extra.std() / np.sqrt(n), violation_steps=per_ep.viol.mean(), violation_steps_se=per_ep.viol.std() / np.sqrt(n),
                 share_episodes_violating=per_ep.vep.mean(), mean_max_excursion_pu=per_ep.exc.mean(), ms_per_step=per_ep.ms.mean())
        if m.startswith("PPO"):
            sd = g.groupby("seed").agg(c=("cost_eur", "mean"), v=("viol_steps", "mean"))
            r["seed_range_cost"] = f"{sd.c.min():.1f}-{sd.c.max():.1f}"; r["seed_range_violation_steps"] = f"{sd.v.min():.2f}-{sd.v.max():.2f}"
        rows.append(r)
    t = pd.DataFrame(rows)
    t["order"] = t.method.map({m: i for i, m in enumerate(ORDER)})
    t = t.sort_values(["kind", "order"]).drop(columns="order")
    t.round(3).to_csv(RES / "summary_controllers.csv", index=False)
    print(t.round(2).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, (kind, col) in enumerate((("nominal", "#4C78A8"), ("disturbed", "#E45756"))):
        s = t[t.kind == kind].set_index("method").reindex([m for m in ORDER if m in set(t.method)])
        ax[0].barh(np.arange(len(s)) + (0.2 if k else -0.2), s.violation_steps, 0.4, color=col, label=kind)
        ax[1].barh(np.arange(len(s)) + (0.2 if k else -0.2), s.extra_cost_vs_ideal, 0.4, color=col, label=kind)
    for x, ttl in zip(ax, ("violation steps per day", "extra cost over the ideal plan (EUR/day)")):
        x.set_yticks(np.arange(len(s))); x.set_yticklabels(s.index); x.invert_yaxis(); x.set_xlabel(ttl)
    ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "controllers.png", dpi=140)
    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for algo, col in (("lag", "#4C78A8"), ("pen", "#E45756")):
        for s in range(3):
            h = pd.read_csv(RES / f"train_{algo}_s{s}.csv")
            ax[0].plot(h.it, h.eur.rolling(10, min_periods=1).mean(), color=col, alpha=0.7, label="PPO-Lagrangian" if (algo, s) == ("lag", 0) else ("PPO-penalty" if (algo, s) == ("pen", 0) else None))
            ax[1].plot(h.it, h.cost.rolling(10, min_periods=1).mean(), color=col, alpha=0.7)
    ax[0].set_ylabel("training cost (EUR/day)"); ax[1].set_ylabel("constraint cost per day"); ax[1].set_yscale("log")
    for x in ax: x.set_xlabel("iteration")
    ax[0].legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "training.png", dpi=140)


if __name__ == "__main__":
    main()
