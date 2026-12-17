import numpy as np
import pandapower.networks as pn
import pytest
from gridrl import dynamics as dy


@pytest.fixture(scope="module")
def cm():
    return dy.build(pn.case9, [23.64, 6.4, 3.01], [0.0608, 0.1198, 0.1813], [2.0, 2.0, 2.0])


def test_operating_point_is_equilibrium(cm):
    x0 = np.concatenate([cm.delta, np.zeros(cm.n)])
    assert np.abs(cm.rhs(x0)).max() < 1e-9


def test_linearisation_matches_numerical_jacobian(cm):
    A, B, C = dy.linearise(cm)
    x0 = np.concatenate([cm.delta, np.zeros(cm.n)])
    J = np.zeros((6, 6)); f0 = cm.rhs(x0)
    for k in range(6):
        xp = x0.copy(); xp[k] += 1e-6
        J[:, k] = (cm.rhs(xp) - f0) / 1e-6
    ev_num = np.sort_complex(np.round(np.linalg.eigvals(J), 3))
    ev_lin = np.sort_complex(np.round(np.append(np.linalg.eigvals(A), 0.0), 3))
    assert np.allclose(ev_num, ev_lin, atol=2e-3)


def test_linear_model_tracks_nonlinear_for_small_step(cm):
    from scipy.integrate import solve_ivp
    A, B, C = dy.linearise(cm)
    dpm = np.array([0.0, 0.01, 0.0])
    x0 = np.concatenate([cm.delta, np.zeros(3)])
    sol = solve_ivp(lambda t, x: cm.rhs(x, dpm), (0, 5), x0, t_eval=np.linspace(0, 5, 201), rtol=1e-9, atol=1e-11)
    w_nl = sol.y[3:, :]
    from scipy.linalg import expm
    M = expm(np.block([[A, B[:, [1]]], [np.zeros((1, 6))]]) * 0.025)
    x = np.zeros((5, 1)); w_lin = []
    for k in range(201):
        w_lin.append((C @ x).ravel() * 0.01 if False else (C @ x).ravel())
        x = M[:5, :5] @ x + M[:5, 5:] * 0.01
    w_lin = np.array(w_lin).T
    assert np.abs(w_nl - w_lin).max() < 0.05 * np.abs(w_nl).max()


def test_balanced_truncation_keeps_dc_gain_within_1pct_and_respects_bound(cm):
    A, B, C = dy.linearise(cm)
    Bi = B[:, [1]]
    Ar, Br, Cr, hsv = dy.balanced_truncation(A, Bi, C, 3)
    g = -C @ np.linalg.solve(A, Bi); gr = -Cr @ np.linalg.solve(Ar, Br)
    assert np.allclose(g, gr, rtol=1e-2)      # balanced truncation keeps the DC gain only approximately
    assert dy.hinf_error(A, Bi, C, Ar, Br, Cr) <= 2 * hsv[3:].sum() + 1e-6
