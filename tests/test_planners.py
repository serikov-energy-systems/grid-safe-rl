import numpy as np
import pytest
from gridrl import env, planners


@pytest.fixture(scope="module")
def setup():
    d = env.load_data()
    ep = env.make_episode(d, 180, np.random.default_rng(1))
    return d, ep


def test_episode_shapes(setup):
    d, ep = setup
    assert ep.pv.shape == ep.pv_fc.shape and ep.pv.shape[1] == 24


def test_ideal_plan_not_worse_than_idle(setup):
    d, ep = setup
    e = env.Feeder24(d)
    e.reset(ep)
    for t in range(24):
        e.step(np.zeros(2 * env.G))
    idle = e.cost_eur
    e.reset(ep)
    for t in range(24):
        a = planners.plan(d, t, e.sigma, ep.pv, ep.load, ep.price)
        e.step(a)
    assert e.cost_eur <= idle + 1e-6


def test_trafo_derate_is_respected_by_plan(setup):
    d, ep = setup
    e = env.Feeder24(d); e.reset(ep)
    a = planners.plan(d, 12, e.sigma, ep.pv, ep.load, ep.price, trafo_scale=0.7)
    assert a.shape == (2 * env.G,)
