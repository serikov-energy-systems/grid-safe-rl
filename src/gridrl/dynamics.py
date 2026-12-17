"""Classical multi-machine model (swing equations, constant-impedance loads), its linearisation and balanced truncation.

Network data come from the pandapower case networks (case9: WSCC three-machine nine-bus system). Machine data are inputs:
for the nine-bus system the textbook values H = 23.64, 6.40, 3.01 s and Xd' = 0.0608, 0.1198, 0.1813 p.u. on 100 MVA are used
as widely reproduced in the literature; the damping coefficient D is ASSUMED because the classical model has none.

State of the linear model: relative rotor angles (machine 1 is the reference) and speed deviations; input: step in mechanical
power of one machine (a load step seen by that machine); output: speed deviations of the machines.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.linalg as la
import pandapower as pp

W0 = 2 * np.pi * 60.0


@dataclass
class Classical:
    E: np.ndarray            # internal voltage magnitudes
    delta: np.ndarray        # rotor angles (rad)
    Pm: np.ndarray
    Y: np.ndarray            # reduced admittance between internal nodes
    H: np.ndarray
    D: np.ndarray

    @property
    def n(self) -> int:
        return len(self.H)

    def pe(self, delta: np.ndarray) -> np.ndarray:
        d = delta[:, None] - delta[None, :]
        G, B = self.Y.real, self.Y.imag
        return self.E * (self.E[None, :] * (G * np.cos(d) + B * np.sin(d))).sum(1)

    def rhs(self, x: np.ndarray, dpm: np.ndarray | None = None) -> np.ndarray:
        """Nonlinear dynamics for x = [delta (n), dw (n)] with delta absolute; dw in p.u."""
        n = self.n
        delta, dw = x[:n], x[n:]
        pm = self.Pm + (0 if dpm is None else dpm)
        return np.concatenate([W0 * dw, (pm - self.pe(delta) - self.D * dw) / (2 * self.H)])


def build(case, H, xd, D, gen_buses=None) -> Classical:
    """Reduce the network onto the internal nodes of the machines and compute the operating point from a power flow."""
    net = case()
    pp.runpp(net, init="flat")
    ppc = net._ppc
    Ybus = ppc["internal"]["Ybus"].toarray()
    lookup = net._pd2ppc_lookups["bus"]
    base = net.sn_mva
    gens = [(int(net.ext_grid.bus.iloc[0]), "slack")] + [(int(b), "gen") for b in net.gen.bus]
    if gen_buses is not None:
        gens = gen_buses
    ppc_bus = lambda b: int(lookup[b])             # noqa: E731
    V = net.res_bus.vm_pu.values * np.exp(1j * np.deg2rad(net.res_bus.va_degree.values))
    S = {}
    for b, kind in gens:
        if kind == "slack":
            p = float(net.res_ext_grid.p_mw.iloc[0]); q = float(net.res_ext_grid.q_mvar.iloc[0])
        else:
            i = int(np.where(net.gen.bus.values == b)[0][0])
            p = float(net.res_gen.p_mw.iloc[i]); q = float(net.res_gen.q_mvar.iloc[i])
        S[b] = (p + 1j * q) / base
    nb = Ybus.shape[0]
    Yn = Ybus.copy()
    for k in range(len(net.load)):                  # loads as constant admittance at the solved voltage
        b = ppc_bus(int(net.load.bus.iloc[k]))
        s = (net.load.p_mw.iloc[k] + 1j * net.load.q_mvar.iloc[k]) / base
        Yn[b, b] += np.conj(s) / abs(V[int(net.load.bus.iloc[k])]) ** 2
    m = len(gens)
    # append internal nodes behind xd'
    Yaug = np.zeros((nb + m, nb + m), complex)
    Yaug[:nb, :nb] = Yn
    Einit = np.zeros(m, complex)
    for k, (b, _) in enumerate(gens):
        pb = ppc_bus(b)
        y = 1.0 / (1j * xd[k])
        Yaug[nb + k, nb + k] += y; Yaug[pb, pb] += y; Yaug[nb + k, pb] -= y; Yaug[pb, nb + k] -= y
        Iinj = np.conj(S[b] / V[b])
        Einit[k] = V[b] + 1j * xd[k] * Iinj
    keep = np.arange(nb, nb + m); elim = np.arange(nb)
    Yred = Yaug[np.ix_(keep, keep)] - Yaug[np.ix_(keep, elim)] @ np.linalg.solve(Yaug[np.ix_(elim, elim)], Yaug[np.ix_(elim, keep)])
    E = np.abs(Einit); delta = np.angle(Einit)
    cm = Classical(E, delta, np.zeros(m), Yred, np.asarray(H, float), np.asarray(D, float))
    cm.Pm = cm.pe(delta)                           # mechanical power equals electrical power at the operating point
    return cm


def linearise(cm: Classical):
    """Linear model with states [delta_2 - delta_1, ..., delta_n - delta_1, dw_1..dw_n]; returns A, B (input: dPm of each machine), C."""
    n = cm.n
    d0 = cm.delta
    G, B = cm.Y.real, cm.Y.imag
    dd = d0[:, None] - d0[None, :]
    K = np.zeros((n, n))                            # dPe_i / d delta_j
    for i in range(n):
        for j in range(n):
            if i != j:
                K[i, j] = cm.E[i] * cm.E[j] * (G[i, j] * np.sin(dd[i, j]) - B[i, j] * np.cos(dd[i, j]))
        K[i, i] = -K[i].sum()
    # absolute angles: x_abs = [delta, dw]; reduce with delta_1 as reference: delta_j = delta_1 + r_j
    Aabs = np.zeros((2 * n, 2 * n))
    Aabs[:n, n:] = W0 * np.eye(n)
    Aabs[n:, :n] = -np.diag(1 / (2 * cm.H)) @ K
    Aabs[n:, n:] = -np.diag(cm.D / (2 * cm.H))
    Babs = np.zeros((2 * n, n)); Babs[n:, :] = np.diag(1 / (2 * cm.H))
    T = np.zeros((2 * n, 2 * n - 1))                # x_abs = T z, z = [r_2..r_n, dw]
    T[0, :] = 0
    for j in range(1, n):
        T[j, j - 1] = 1.0
    T[n:, n - 1:] = np.eye(n)
    # delta_1 is free (common angle shift is not observable): dynamics of z follow from rows excluding delta_1
    Tl = np.zeros((2 * n - 1, 2 * n))
    for j in range(1, n):
        Tl[j - 1, j] = 1.0; Tl[j - 1, 0] = -1.0
    Tl[n - 1:, n:] = np.eye(n)
    A = Tl @ Aabs @ T
    Bm = Tl @ Babs
    C = np.zeros((n, 2 * n - 1)); C[:, n - 1:] = np.eye(n)
    return A, Bm, C


def modes(A: np.ndarray) -> list[tuple[float, float]]:
    """(frequency in Hz, damping ratio) of the oscillatory modes."""
    ev = la.eigvals(A)
    out = []
    for e in ev:
        if e.imag > 1e-6:
            out.append((e.imag / (2 * np.pi), -e.real / abs(e)))
    return sorted(out)


def balanced_truncation(A, B, C, r: int):
    """Balanced truncation of a stable system; returns (Ar, Br, Cr, hankel singular values)."""
    Wc = la.solve_continuous_lyapunov(A, -B @ B.T)
    Wo = la.solve_continuous_lyapunov(A.T, -C.T @ C)
    Lc = la.cholesky(Wc + 1e-14 * np.eye(len(A)), lower=True)
    Lo = la.cholesky(Wo + 1e-14 * np.eye(len(A)), lower=True)
    U, s, Vt = la.svd(Lo.T @ Lc)
    S = np.diag(s[:r] ** -0.5)
    Tm = Lc @ Vt.T[:, :r] @ S
    Ti = S @ U[:, :r].T @ Lo.T
    return Ti @ A @ Tm, Ti @ B, C @ Tm, s


def hinf_error(A, B, C, Ar, Br, Cr, freqs=np.logspace(-2, 2.5, 600)) -> float:
    """Peak singular value of the error system G - Gr over a frequency grid (rad/s), a lower bound of the H-infinity norm."""
    worst = 0.0
    for w in freqs:
        G = C @ np.linalg.solve(1j * w * np.eye(len(A)) - A, B)
        Gr = Cr @ np.linalg.solve(1j * w * np.eye(len(Ar)) - Ar, Br)
        worst = max(worst, np.linalg.norm(G - Gr, 2))
    return float(worst)
