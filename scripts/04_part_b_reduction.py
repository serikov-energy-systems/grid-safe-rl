"""Part B: linearised classical multi-machine models and balanced truncation.

Case 1: WSCC nine-bus system (3 machines, 5 states). Case 2: New England 39-bus network (10 machines, 19 states) with ASSUMED
machine data (inertia and transient reactance drawn at random, damping assumed), to show the reduction on a larger system.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd
import pandapower.networks as pn
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gridrl import dynamics as dy

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"


def simulate(A, B, C, u, steps, dt, batch: int = 400):
    """Step responses by exact discretisation and a time-stepping loop. `batch` step amplitudes are simulated at once (columns), so the
    cost per step grows with the square of the number of states; the response returned is the one for amplitude u."""
    from scipy.linalg import expm
    n = len(A)
    M = expm(np.block([[A, B], [np.zeros((1, n + 1))]]) * dt)
    Ad, Bd = M[:n, :n], M[:n, n:]
    amp = u * np.linspace(0.5, 1.5, batch)[None, :]
    amp[0, 0] = u
    x = np.zeros((n, batch)); y = np.empty((steps, C.shape[0]))
    for k in range(steps):
        y[k] = (C @ x)[:, 0]
        x = Ad @ x + Bd @ amp
    return y


def study(name, A, B, C, ranks, inp):
    n = len(A)
    Bi = B[:, [inp]]
    rows = []
    _, _, _, hsv = dy.balanced_truncation(A, Bi, C, n)
    t = np.arange(0, 20, 0.002)
    t0 = time.perf_counter()
    for _ in range(3):
        yf = simulate(A, Bi, C, 0.1, len(t), 0.002)
    t_full = (time.perf_counter() - t0) / 3
    for r in ranks:
        Ar, Br, Cr, _ = dy.balanced_truncation(A, Bi, C, r)
        t0 = time.perf_counter()
        for _ in range(3):
            yr = simulate(Ar, Br, Cr, 0.1, len(t), 0.002)
        t_r = (time.perf_counter() - t0) / 3
        herr = dy.hinf_error(A, Bi, C, Ar, Br, Cr)
        bound = 2 * hsv[r:].sum()
        rows.append(dict(system=name, states=n, kept=r, hinf_error_grid=herr, bound_2sum_discarded_hsv=bound,
                         step_rmse_over_peak=float(np.sqrt(np.mean((yf - yr) ** 2)) / np.abs(yf).max()),
                         sim_time_full_ms=1e3 * t_full, sim_time_reduced_ms=1e3 * t_r, speedup=t_full / t_r))
    return pd.DataFrame(rows), hsv, (t, yf)


def main() -> None:
    out = {}
    cm9 = dy.build(pn.case9, [23.64, 6.4, 3.01], [0.0608, 0.1198, 0.1813], [2.0, 2.0, 2.0])
    A9, B9, C9 = dy.linearise(cm9)
    out["case9_modes_hz_damping"] = [(float(f), float(z)) for f, z in dy.modes(A9)]
    r9, hsv9, _ = study("WSCC 9-bus", A9, B9, C9, [2, 3, 4], inp=1)
    rng = np.random.default_rng(4)
    net = pn.case39()
    m = len(net.gen) + 1
    H = rng.uniform(3.0, 8.0, m)
    # transient reactance 0.3 p.u. on the machine rating; rating assumed 1.25 times the dispatched power (at least 100 MVA), system base 100 MVA
    pg = np.abs(np.r_[net.gen.p_mw.values, 500.0]).clip(100)
    xd = 0.3 * 100.0 / (1.25 * pg)
    cm39 = dy.build(pn.case39, H, xd, np.full(m, 2.0))
    A39, B39, C39 = dy.linearise(cm39)
    out["case39_modes_hz_damping_first5"] = [(float(f), float(z)) for f, z in dy.modes(A39)[:5]]
    out["case39_stable"] = bool(np.linalg.eigvals(A39).real.max() < 1e-6)
    r39, hsv39, _ = study("New England 39-bus, assumed machine data", A39, B39, C39, [4, 6, 8, 10], inp=2)
    net118 = pn.case118()
    m118 = len(net118.gen) + 1
    H118 = rng.uniform(3.0, 8.0, m118)
    pg118 = np.abs(np.r_[net118.gen.p_mw.values, 100.0]).clip(100)
    cm118 = dy.build(pn.case118, H118, 0.3 * 100.0 / (1.25 * pg118), np.full(m118, 2.0))
    A118, B118, C118 = dy.linearise(cm118)
    r118, hsv118, _ = study("IEEE 118-bus, assumed machine data", A118, B118, C118, [10, 20, 30], inp=2)
    out["case118_stable"] = bool(np.linalg.eigvals(A118).real.max() < 1e-6)
    res = pd.concat([r9, r39, r118])
    res.round(5).to_csv(RES / "model_reduction.csv", index=False)
    pd.DataFrame({"case9": pd.Series(hsv9), "case39": pd.Series(hsv39)}).to_csv(RES / "hankel_singular_values.csv", index=False)
    (RES / "part_b.json").write_text(json.dumps(out, indent=1))
    # figure: speed response of machine 1 to a 0.1 p.u. step in Pm of machine 2, full vs reduced (nine-bus)
    t = np.arange(0, 10, 0.002)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    Bi = B9[:, [1]]
    for r, ls in [(5, "-"), (3, "--"), (2, ":")]:
        Ar, Br, Cr, _ = dy.balanced_truncation(A9, Bi, C9, r) if r < 5 else (A9, Bi, C9, None)
        y = simulate(Ar, Br, Cr, 0.1, len(t), 0.002)
        ax[0].plot(t, y[:, 0] * 60, ls, label=f"{r} states" if r < 5 else "full (5 states)")
    ax[0].set_xlabel("s"); ax[0].set_ylabel("speed deviation of machine 1 (Hz)"); ax[0].legend(frameon=False)
    ax[0].set_title("WSCC 9-bus, step in Pm of machine 2")
    ax[1].semilogy(np.arange(1, len(hsv9) + 1), hsv9, "o-", label="9-bus"); ax[1].semilogy(np.arange(1, len(hsv39) + 1), hsv39, "s-", label="39-bus (assumed data)")
    ax[1].set_xlabel("index"); ax[1].set_ylabel("Hankel singular value"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "model_reduction.png", dpi=140)
    print(res.round(4).to_string()); print(out)


if __name__ == "__main__":
    main()
