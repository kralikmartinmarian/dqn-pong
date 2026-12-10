"""Vyhodnocovacie sady súperov a meranie výkonu / nadhodnocovania Q."""
from __future__ import annotations

import numpy as np
import torch

from .env import VecPong, PongConfig, BotParams, bot_action

# Validačná sada (na early stopping / výber modelu) – mimo rozsahu tréningových súperov.
# Testovacia sada – iné seedy + mimo-distribučná fyzika; reportuje sa len na konci.
SUITES = {
    "val": [
        ("tracker_80", dict(move=0.8, noise=0.0, predict=False), {}),
        ("predictor_60", dict(move=0.6, noise=0.05, predict=True), {}),
        ("tracker_fast_ball", dict(move=0.7, noise=0.03, predict=False), {"speed_scale": 1.2}),
    ],
    "test": [
        ("tracker_75", dict(move=0.75, noise=0.02, predict=False), {}),
        ("predictor_65", dict(move=0.65, noise=0.03, predict=True), {}),
        ("tracker_fast", dict(move=1.0, noise=0.0, predict=False), {}),
        ("predictor_perfect", dict(move=1.0, noise=0.0, predict=True), {}),
        ("predictor_small_paddle", dict(move=0.9, noise=0.02, predict=True), {"paddle_h": 0.14}),
        ("predictor_fast_ball", dict(move=0.9, noise=0.02, predict=True), {"speed_scale": 1.3}),
        ("sluggish_noisy", dict(move=0.5, noise=0.1, predict=False), {}),
    ],
}


@torch.no_grad()
def greedy(net, obs, device):
    return net(torch.as_tensor(obs, device=device)).argmax(1).cpu().numpy()


@torch.no_grad()
def play_vs_bot(net, device, bot_kw, cfg_kw, n_envs=32, steps=3000, seed=0, gamma=0.99):
    cfg = PongConfig(**cfg_kw)
    env = VecPong(n_envs, cfg, seed=seed)
    rng = np.random.default_rng(seed + 1)
    bp = BotParams.fixed(n_envs, bot_kw["move"], bot_kw["noise"], bot_kw["predict"])
    won = lost = hits = 0
    qs = np.zeros((steps, n_envs), np.float32)
    rs = np.zeros((steps, n_envs), np.float32)
    ds = np.zeros((steps, n_envs), bool)
    for t in range(steps):
        o0 = env.obs(0)
        q = net(torch.as_tensor(o0, device=device))
        a0 = q.argmax(1)
        qs[t] = q.max(1).values.cpu().numpy()
        a1 = bot_action(env.obs(1), bp, rng, cfg)
        rew, term, trunc, info = env.step(a0.cpu().numpy(), a1)
        rs[t], ds[t] = rew[0], term | trunc
        won += int((info["scorer"] == 0).sum()); lost += int((info["scorer"] == 1).sum())
        hits += int(info["hit"][0].sum())
        env.reset(term | trunc)
    # skutočný diskontovaný výnos vs. predikovaný Q (nadhodnotenie)
    G = np.zeros(n_envs, np.float32); ret = np.zeros_like(rs)
    for t in reversed(range(steps)):
        G = rs[t] + gamma * G * (~ds[t]); ret[t] = G
    valid = slice(0, steps - 500)
    bias = float((qs[valid] - ret[valid]).mean())
    pts = max(won + lost, 1)
    return {"winrate": won / pts, "points": pts, "hits_per_point": hits / pts, "q_bias": bias,
            "mean_q": float(qs[valid].mean())}


def run_suite(net, device, suite="val", seed=123, steps=3000):
    out = {}
    for name, bot_kw, cfg_kw in SUITES[suite]:
        out[name] = play_vs_bot(net, device, bot_kw, cfg_kw, seed=seed, steps=steps)
    out["mean_winrate"] = float(np.mean([v["winrate"] for k, v in out.items() if isinstance(v, dict)]))
    return out


@torch.no_grad()
def head_to_head(net_a, net_b, device, n_envs=64, steps=4000, seed=7, cfg_kw=None):
    """Sieť A (vľavo) proti sieti B (vpravo). Vráti podiel bodov A."""
    cfg = PongConfig(**(cfg_kw or {}))
    env = VecPong(n_envs, cfg, seed=seed)
    won = lost = 0
    for _ in range(steps):
        a0 = greedy(net_a, env.obs(0), device)
        a1 = greedy(net_b, env.obs(1), device)
        rew, term, trunc, info = env.step(a0, a1)
        won += int((info["scorer"] == 0).sum()); lost += int((info["scorer"] == 1).sum())
        env.reset(term | trunc)
    return {"a_winrate": won / max(won + lost, 1), "points": won + lost}
