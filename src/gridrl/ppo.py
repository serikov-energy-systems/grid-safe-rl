"""PPO with a Lagrangian constraint (PPO-Lagrangian) and a penalty variant, written for the day-long feeder task."""
from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from .env import Data, Feeder24, make_episode, G

REWARD_SCALE = 10.0           # the environment returns -EUR/100; the agent sees -EUR/10


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))
        self.vr, self.vc = mlp(obs_dim, 1), mlp(obs_dim, 1)

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def act(self, o, deterministic=False):
        with torch.no_grad():
            d = self.dist(torch.as_tensor(o, dtype=torch.float32))
            a = d.mean if deterministic else d.sample()
            return a.numpy(), float(d.log_prob(a).sum())


@dataclass
class Config:
    iterations: int = 300
    episodes: int = 16
    epochs: int = 8
    minibatch: int = 96
    lr: float = 3e-4
    clip: float = 0.2
    lam_gae: float = 0.95
    cost_limit: float = 0.3          # allowed mean constraint cost per episode (sum of step costs)
    lagrange: bool = True            # False: unconstrained PPO with a fixed penalty in the reward
    penalty: float = 1.0             # reward penalty per unit of constraint cost (penalty variant)
    lam_lr: float = 0.05
    seed: int = 0


def rollout(agent: Agent, env: Feeder24, eps, deterministic=False):
    obs_l, act_l, lp_l, rew_l, cost_l, done_l = [], [], [], [], [], []
    for ep in eps:
        o = env.reset(ep)
        for t in range(24):
            a, lp = agent.act(o, deterministic)
            o2, r, c, done, info = env.step(a)
            obs_l.append(o); act_l.append(a); lp_l.append(lp); rew_l.append(r * REWARD_SCALE); cost_l.append(c); done_l.append(done)
            o = o2
    return (np.array(obs_l, np.float32), np.array(act_l, np.float32), np.array(lp_l, np.float32), np.array(rew_l, np.float32),
            np.array(cost_l, np.float32), np.array(done_l))


def gae(r, v, done, lam):
    adv = np.zeros_like(r)
    last = 0.0
    for t in reversed(range(len(r))):
        nv = 0.0 if done[t] else v[t + 1]
        delta = r[t] + nv - v[t]
        last = delta + (0.0 if done[t] else lam * last)
        adv[t] = last
    return adv, adv + v[: len(r)]


def train(data: Data, train_days: np.ndarray, cfg: Config, log=print):
    torch.manual_seed(cfg.seed); rng = np.random.default_rng(cfg.seed)
    env = Feeder24(data)
    agent = Agent(env.obs_dim, 2 * G)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr)
    lam = 1.0 if cfg.lagrange else 0.0
    hist = []
    t0 = time.time()
    for it in range(cfg.iterations):
        eps = [make_episode(data, int(rng.choice(train_days)), rng, pv_err=float(rng.uniform(0.15, 0.35))) for _ in range(cfg.episodes)]
        obs, act, lp, rew, cost, done = rollout(agent, env, eps)
        if not cfg.lagrange:
            rew = rew - cfg.penalty * cost
        with torch.no_grad():
            o = torch.as_tensor(obs)
            vr, vc = agent.vr(o).squeeze(-1).numpy(), agent.vc(o).squeeze(-1).numpy()
        vr_ext, vc_ext = np.append(vr, 0.0), np.append(vc, 0.0)
        ar, tr = gae(rew, vr_ext, done, cfg.lam_gae)
        ac, tc = gae(cost, vc_ext, done, cfg.lam_gae)
        ar = (ar - ar.mean()) / (ar.std() + 1e-8)
        ac = ac - ac.mean()
        mean_cost = float(cost.reshape(cfg.episodes, 24).sum(1).mean())
        if cfg.lagrange:
            lam = max(0.0, lam + cfg.lam_lr * (mean_cost - cfg.cost_limit))
        n = len(obs)
        O, A, LP = map(torch.as_tensor, (obs, act, lp))
        AR, AC, TR, TC = map(lambda x: torch.as_tensor(x, dtype=torch.float32), (ar, ac, tr, tc))
        for _ in range(cfg.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, cfg.minibatch):
                idx = torch.as_tensor(perm[s:s + cfg.minibatch])
                d = agent.dist(O[idx])
                newlp = d.log_prob(A[idx]).sum(-1)
                ratio = (newlp - LP[idx]).exp()
                adv = (AR[idx] - lam * AC[idx] / (AC.std() + 1e-8)) / (1.0 + lam)
                pl = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
                vl = ((agent.vr(O[idx]).squeeze(-1) - TR[idx]) ** 2).mean() + ((agent.vc(O[idx]).squeeze(-1) - TC[idx]) ** 2).mean()
                loss = pl + 0.5 * vl - 0.001 * d.entropy().sum(-1).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
        ret = float(rew.reshape(cfg.episodes, 24).sum(1).mean()) / REWARD_SCALE * 10.0
        hist.append(dict(it=it, eur=-ret if cfg.lagrange else float("nan"), cost=mean_cost, lam=lam, time=time.time() - t0))
        if it % 20 == 0:
            log(f"it {it} mean cost signal {mean_cost:.3f} lambda {lam:.3f} {time.time() - t0:.0f}s")
    return agent, hist
