"""Optimisation-based controllers on the same action space as the learning agent: perfect-foresight plan, deterministic,
stochastic and robust model predictive control, and a droop rule.

The planning model is LinDistFlow (linear voltages v = V0 + R p + X q); the environment runs the exact power flow, so a
margin on the voltage limits absorbs the linearisation error. Voltages are constrained at the leaf buses of the feeder,
where the extremes of a radial feeder occur; the environment checks every bus.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from .env import Data, G, T, ETA, HOURS, WEAR, TRAFO_LIMIT
from .network import V_MIN, V_MAX, V_SLACK

MARGIN = 0.004
REACTIVE_COST = 0.05       # EUR per MVAr-hour: reactive power is used only where it helps (it adds to the apparent power on the branches)
BRANCH_LIMIT = 0.93        # share of a branch rating used as the limit on active power (reactive flow is not in the LP)
BIG_V, BIG_P = 1e4, 1e3


def subtree(d: Data) -> np.ndarray:
    """Sub[i, j] = 1 if bus j is at or below branch i (branch i joins bus i to its parent); cached on the data object."""
    if not hasattr(d, "_sub"):
        f = d.feeder
        sub = np.zeros((f.n, f.n))
        for j in range(f.n):
            k = j
            while k >= 0:
                sub[k, j] = 1.0
                k = int(f.parent[k])
        d._sub = sub
    return d._sub


def plan(d: Data, t0: int, sigma: np.ndarray, pv_fc: np.ndarray, load: np.ndarray, price: np.ndarray, scenarios: np.ndarray | None = None,
         robust: tuple[float, float] | None = None, margin: float = MARGIN, trafo_scale: float = 1.0) -> np.ndarray:
    """Solve the plan for hours t0..23 and return the first-hour action (2G,).

    scenarios: optional array (S, n, 24) of PV scenarios (stochastic); the actions are common to all scenarios.
    robust: (delta, gamma) tightens the voltage limits by the worst deviation of the PV forecast by +-delta for at most
    a share gamma of the PV buses (Bertsimas-Sim budget on the constraint coefficients).
    """
    H = T - t0
    f = d.feeder
    L = d.leaves
    RM = d.Rm[np.ix_(L, np.arange(f.n))] @ d.M                  # (leaves, G): voltage effect of battery power
    XQ = d.Xm[np.ix_(L, np.arange(f.n))] @ d.Q
    scen = np.asarray(scenarios) if scenarios is not None else pv_fc[None]
    S = scen.shape[0]
    # variable layout per hour: ud (G), uc (G), r (G), sigma_next (G); then slacks sv (S*H), st (H)
    nvh = 5 * G                                                 # ud, uc, r, sigma_next and |r|
    nv = nvh * H + S * H + H
    iv = lambda h, k, g: h * nvh + k * G + g                    # noqa: E731
    isv = lambda s, h: nvh * H + s * H + h                      # noqa: E731
    ist = lambda h: nvh * H + S * H + h                         # noqa: E731
    cost = np.zeros(nv)
    lb, ub = np.zeros(nv), np.full(nv, np.inf)
    mb = d.M.sum(0)                                             # battery MW per group
    for h in range(H):
        t = t0 + h
        for g in range(G):
            cost[iv(h, 0, g)] = -price[t] * mb[g] + WEAR * mb[g]   # discharge lowers import; wear on discharge
            cost[iv(h, 1, g)] = price[t] * mb[g]
            ub[iv(h, 0, g)] = ub[iv(h, 1, g)] = 1
            lb[iv(h, 2, g)], ub[iv(h, 2, g)] = -1, 1
            ub[iv(h, 3, g)] = 1
            ub[iv(h, 4, g)] = 1
            cost[iv(h, 4, g)] = REACTIVE_COST * d.Q[:, g].sum()
        cost[ist(h)] = BIG_P
        for s in range(S):
            cost[isv(s, h)] = BIG_V / S
    # constant part of the import cost: price * (load - pv) is independent of the actions and omitted
    rows, cols, vals, lo, up = [], [], [], [], []
    r = 0
    for h in range(H):                                          # state of charge
        for g in range(G):
            rows += [r, r, r, r]; cols += [iv(h, 3, g), iv(h, 0, g), iv(h, 1, g), iv(h, 3, g)]
            vals += [1.0, 1.0 / (ETA * HOURS), -ETA / HOURS, 0.0]
            if h > 0:
                rows.append(r); cols.append(iv(h - 1, 3, g)); vals.append(-1.0)
                lo.append(0.0); up.append(0.0)
            else:
                lo.append(sigma[g]); up.append(sigma[g])
            r += 1
    for h in range(H):                                          # |r| <= ar
        for g in range(G):
            for sg in (1.0, -1.0):
                rows += [r, r]; cols += [iv(h, 4, g), iv(h, 2, g)]; vals += [1.0, sg]
                lo.append(0.0); up.append(np.inf); r += 1
    for g in range(G):                                          # end of day at least half full
        rows.append(r); cols.append(iv(H - 1, 3, g)); vals.append(1.0); lo.append(0.5); up.append(np.inf); r += 1
    marg = np.zeros((len(L), H))
    if robust is not None:
        delta, gamma = robust
        k = int(np.ceil(gamma * (d.pvr > 0).sum()))
        for h in range(H):
            terms = np.abs(d.Rm[np.ix_(L, np.arange(f.n))]) * (delta * pv_fc[:, t0 + h])[None, :]
            marg[:, h] = np.sort(terms, axis=1)[:, -k:].sum(1)
    for s in range(S):
        for h in range(H):
            t = t0 + h
            inj = scen[s][:, t] - load[:, t]
            c0 = V_SLACK + d.Rm[np.ix_(L, np.arange(f.n))] @ inj
            A = np.zeros((len(L), nv))
            for g in range(G):
                A[:, iv(h, 0, g)] = RM[:, g]; A[:, iv(h, 1, g)] = -RM[:, g]; A[:, iv(h, 2, g)] = -XQ[:, g]
            A[:, isv(s, h)] = -1.0                              # v - sv <= Vmax - margin
            B = A.copy(); B[:, isv(s, h)] = 1.0                 # v + sv >= Vmin + margin
            m_ = margin + marg[:, h]
            blk = sp.csr_matrix(A); rr = np.arange(r, r + len(L))
            rows += list(np.repeat(rr, blk.getnnz(axis=1))); cols += list(blk.indices); vals += list(blk.data)
            lo += [-np.inf] * len(L); up += list(V_MAX - m_ - c0); r += len(L)
            blk = sp.csr_matrix(B); rr = np.arange(r, r + len(L))
            rows += list(np.repeat(rr, blk.getnnz(axis=1))); cols += list(blk.indices); vals += list(blk.data)
            lo += list(V_MIN + m_ - c0); up += [np.inf] * len(L); r += len(L)
    for h in range(H):                                          # transformer import within the loading limit (both directions)
        t = t0 + h
        imp0 = float((load[:, t] - pv_fc[:, t]).sum())          # nominal import without the batteries
        for g in range(G):
            rows.append(r); cols.append(iv(h, 0, g)); vals.append(-mb[g])
            rows.append(r); cols.append(iv(h, 1, g)); vals.append(mb[g])
        rows.append(r); cols.append(ist(h)); vals.append(-1.0)
        lo.append(-np.inf); up.append(TRAFO_LIMIT * trafo_scale * d.feeder.rating[0] - imp0); r += 1
        for g in range(G):
            rows.append(r); cols.append(iv(h, 0, g)); vals.append(mb[g])
            rows.append(r); cols.append(iv(h, 1, g)); vals.append(-mb[g])
        rows.append(r); cols.append(ist(h)); vals.append(-1.0)
        lo.append(-np.inf); up.append(TRAFO_LIMIT * trafo_scale * d.feeder.rating[0] + imp0); r += 1
    sub = subtree(d)
    BM = sub @ d.M                                              # active power through each branch per unit battery action
    for h in range(H):                                          # branch loading (P only), branches that can bind
        t = t0 + h
        base = sub @ (load[:, t] - pv_fc[:, t])
        lim = BRANCH_LIMIT * d.feeder.rating * np.where(np.arange(f.n) == 0, trafo_scale, 1.0)
        reach = np.abs(BM).sum(1)
        for i in np.where((np.arange(f.n) > 0) & ((base + reach > lim) | (base - reach < -lim)))[0]:
            for sign in (1.0, -1.0):                            # sign * (base - BM (ud - uc)) <= lim + st
                for g in range(G):
                    rows.append(r); cols.append(iv(h, 0, g)); vals.append(-sign * BM[i, g])
                    rows.append(r); cols.append(iv(h, 1, g)); vals.append(sign * BM[i, g])
                rows.append(r); cols.append(ist(h)); vals.append(-1.0)
                lo.append(-np.inf); up.append(lim[i] - sign * base[i]); r += 1
    Am = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    bounds = list(zip(lb, ub))
    # linprog uses A_ub / A_eq; convert the two-sided rows
    lo, up = np.array(lo), np.array(up)
    eq = lo == up
    Aeq, beq = Am[eq], up[eq]
    Aub_u = Am[~eq & np.isfinite(up)]; bu = up[~eq & np.isfinite(up)]
    Aub_l = -Am[~eq & np.isfinite(lo)]; bl = -lo[~eq & np.isfinite(lo)]
    res = linprog(cost, A_ub=sp.vstack([Aub_u, Aub_l]), b_ub=np.concatenate([bu, bl]), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return np.zeros(2 * G)
    x = res.x
    ud = np.array([x[iv(0, 0, g)] for g in range(G)]); uc = np.array([x[iv(0, 1, g)] for g in range(G)])
    rr = np.array([x[iv(0, 2, g)] for g in range(G)])
    return np.concatenate([ud - uc, rr])


def droop_action(d: Data, env_obs_vm_group: np.ndarray, sigma: np.ndarray, t: int, pv_sum: float, load_sum: float) -> np.ndarray:
    """Rule: batteries charge when the group voltage is high or PV exceeds demand, discharge in the evening; Volt/Var droop."""
    u = np.zeros(G)
    for g in range(G):
        if env_obs_vm_group[g] > 1.035 or pv_sum > load_sum:
            u[g] = -1.0
        elif t >= 17:
            u[g] = 1.0
    r = np.clip((env_obs_vm_group - 1.03) / 0.02, 0, 1)
    return np.concatenate([u, r])
