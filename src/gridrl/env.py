"""Day-long control task on the SimBench feeder: batteries and PV reactive power in a few groups, exact power flow.

Everything is per unit of a 1 MVA base and MW. One episode is one day of 24 hourly steps.
Action (2G numbers in [-1, 1]): for each of G groups of buses, the battery power as a fraction of its rating (positive =
discharge) and the reactive power of the PV inverters as a fraction of their capability (positive = absorb).
Dynamics are exact: every step runs a backward-forward power flow of the feeder.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from .network import Feeder, V_MIN, V_MAX

ROOT = Path(__file__).resolve().parents[2]
T, G = 24, 6
ETA = 0.92                    # one-way battery efficiency (as in the feeder study)
HOURS = 2.0                   # battery energy / power
WEAR = 10.0                   # EUR per MWh discharged (assumed)
QCAP = 0.484                  # reactive capability of an inverter as a share of the PV rating (power factor 0.9)
TRAFO_LIMIT = 0.955           # share of the transformer rating treated as the loading limit


@dataclass
class Data:
    feeder: Feeder
    load: np.ndarray          # (365, n, 24) MW
    pv: np.ndarray
    price: np.ndarray         # (365, 24) EUR/MWh
    batt: np.ndarray          # (n,) MW
    pvr: np.ndarray           # (n,) MW
    group: np.ndarray         # (n,) group index or -1
    M: np.ndarray             # (n, G) battery MW of each group at each bus
    Q: np.ndarray             # (n, G) reactive capability MW of each group
    Rm: np.ndarray            # voltage sensitivity to P (n, n)
    Xm: np.ndarray
    leaves: np.ndarray


def load_data(path: Path = ROOT / "data" / "days.npz", groups: int = G, seed: int = 0) -> Data:
    z = np.load(path)
    f = Feeder(z["parent"], z["r"], z["x"], z["rating"], z["order"])
    batt, pvr = z["batt_mw"], z["pv_mw"]
    R, X = f.sensitivities()
    idx = np.where(batt > 0)[0]
    km = KMeans(groups, n_init=10, random_state=seed).fit(R[idx])
    group = -np.ones(f.n, int)
    group[idx] = km.labels_
    M, Q = np.zeros((f.n, groups)), np.zeros((f.n, groups))
    for b in idx:
        M[b, group[b]] = batt[b]
        Q[b, group[b]] = QCAP * pvr[b]
    has_child = np.zeros(f.n, bool)
    for b in range(f.n):
        if f.parent[b] >= 0:
            has_child[f.parent[b]] = True
    return Data(f, z["load"], z["pv"], z["price"], batt, pvr, group, M, Q, R, X, np.where(~has_child)[0])


@dataclass
class Episode:
    """One day with its disturbances. true = what happens; fc = what the controllers are told in advance."""
    day: int
    load: np.ndarray          # (n, 24) true
    pv: np.ndarray
    price: np.ndarray         # (24,) known day ahead
    pv_fc: np.ndarray         # forecast PV (n, 24)
    load_fc: np.ndarray
    trafo_derate: float = 1.0


def make_episode(d: Data, day: int, rng: np.random.Generator, pv_err: float = 0.25, hourly: float = 0.10,
                 load_jump: float = 0.0, derate: float = 1.0, pv_growth: float = 1.0) -> Episode:
    pv = d.pv[day] * pv_growth
    load = d.load[day].copy()
    if load_jump > 0:                                   # a random third of the buses draws more for three hours
        t0 = rng.integers(0, 21)
        sel = rng.random(d.feeder.n) < 1 / 3
        load[np.ix_(sel, np.arange(t0, t0 + 3))] *= 1 + load_jump
    day_factor = np.exp(rng.normal(0, pv_err))          # forecast = truth * eps (the controller never sees eps)
    eps = day_factor * np.exp(rng.normal(0, hourly, size=(1, T)))
    return Episode(day, load, pv, d.price[day], pv * eps, d.load[day], derate)


class Feeder24:
    """The environment. reset(episode) then step(action) 24 times."""

    obs_dim = 2 + G + 5 + 4 + 3 + G + 2 + 1

    def __init__(self, data: Data):
        self.d = data
        self.f = data.feeder
        self.cap_rating = self.f.rating[0]

    def reset(self, ep: Episode) -> np.ndarray:
        self.ep, self.t = ep, 0
        self.sigma = np.full(G, 0.5)
        self.last = dict(vmax=1.0, vmin=1.0, loading=0.0, gvmax=np.ones(G), ratio=1.0)
        self.violation_steps = 0
        self.max_over = 0.0
        self.cost_eur = 0.0
        return self.obs()

    def obs(self) -> np.ndarray:
        e, t = self.ep, min(self.t, T - 1)
        ang = 2 * np.pi * t / 24
        price = e.price / 100.0
        ahead = lambda a, k: np.array([a[min(t + j, T - 1)] for j in range(1, k + 1)])       # noqa: E731
        pvsum, ldsum = e.pv_fc.sum(0), e.load_fc.sum(0)
        scale = max(self.d.pvr.sum(), 1e-6)
        o = np.concatenate([[np.sin(ang), np.cos(ang)], self.sigma, [price[t]], ahead(price, 4),
                            [pvsum[t] / scale], ahead(pvsum, 3) / scale, ahead(ldsum, 3) / scale,
                            (self.last["gvmax"] - 1.0) * 20, [(self.last["vmax"] - 1.0) * 20, (self.last["vmin"] - 1.0) * 20, self.last["ratio"] - 1.0]])
        return o.astype(np.float32)[: self.obs_dim] if o.size >= self.obs_dim else np.pad(o, (0, self.obs_dim - o.size)).astype(np.float32)

    def feasible_action(self, a: np.ndarray) -> np.ndarray:
        """Clip the battery part so that the state of charge stays in [0, 1]."""
        a = np.clip(np.asarray(a, float), -1, 1).copy()
        u = a[:G]
        up = np.minimum(u, self.sigma * HOURS * ETA)             # discharge limited by stored energy
        dn = np.maximum(u, -(1 - self.sigma) * HOURS / ETA)      # charge limited by free room
        a[:G] = np.where(u >= 0, up, dn)
        return a

    def step(self, action: np.ndarray):
        e, t, d = self.ep, self.t, self.d
        a = self.feasible_action(action)
        u, r = a[:G], a[G:2 * G]
        pb = d.M @ u                                              # MW injected by batteries
        qb = -d.Q @ r                                             # reactive injection (absorb positive r)
        p = e.pv[:, t] - e.load[:, t] + pb
        pf = self.f.power_flow(p[:, None], qb[:, None], tol=1e-8)
        vm = pf["vm"][:, 0]
        loading = pf["branch_mva"][:, 0] / (self.f.rating * np.where(np.arange(self.f.n) == 0, e.trafo_derate, 1.0))
        over, under = max(vm.max() - V_MAX, 0.0), max(V_MIN - vm.min(), 0.0)
        overload = max(loading.max() - 1.0, 0.0)
        viol = over > 1e-4 or under > 1e-4 or overload > 5e-3
        self.violation_steps += int(viol)
        self.max_over = max(self.max_over, over, under)
        grid_mw = -p.sum()                                        # import from the transformer (losses neglected in the cost)
        cost_eur = e.price[t] * grid_mw + WEAR * np.maximum(pb.sum(), 0.0)
        self.cost_eur += cost_eur
        # state of charge update
        self.sigma = self.sigma - np.where(u >= 0, u / ETA, u * ETA) / HOURS
        self.sigma = np.clip(self.sigma, 0, 1)
        gv = np.ones(G)
        for g in range(G):
            sel = d.group == g
            if sel.any():
                gv[g] = vm[sel].max()
        fc_sum = float(e.pv_fc[:, t].sum())
        ratio = float(np.clip(e.pv[:, t].sum() / fc_sum, 0.3, 3.0)) if fc_sum > 0.02 else self.last.get("ratio", 1.0)
        self.last = dict(vmax=float(vm.max()), vmin=float(vm.min()), loading=float(loading.max()), gvmax=gv, ratio=ratio)
        self.t += 1
        done = self.t >= T
        cost_signal = 100.0 * (over + under) / 1.0 + 10.0 * overload          # constraint cost used by the Lagrangian
        if done:                                                  # energy missing at the end is bought back at the mean price
            short = float(np.maximum(0.5 - self.sigma, 0) @ (d.M.sum(0) * HOURS))
            cost_eur += short * float(e.price.mean())
            self.cost_eur += short * float(e.price.mean())
        info = dict(viol=viol, over=over, under=under, overload=overload, cost_eur=cost_eur, vm=vm)
        return (self.obs() if not done else np.zeros(self.obs_dim, np.float32)), float(-cost_eur / 100.0), float(cost_signal), done, info
