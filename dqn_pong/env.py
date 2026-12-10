"""Vektorizované Pong prostredie (numpy) pre DQN.

Súradnice sú normalizované: ihrisko má šírku aj výšku 1.0, y rastie smerom nadol.
Ľavý hráč = index 0, pravý hráč = index 1. Pozorovanie je vždy "zrkadlené" tak,
že hráč, pre ktorého sa počíta, je vľavo – jedna sieť tak môže hrať za obe strany.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

N_ACTIONS = 3
ACTION_NAMES = ["STAY", "UP", "DOWN"]
ACTION_DY = np.array([0.0, -1.0, 1.0], dtype=np.float32)

FEATURE_NAMES = [
    "ball_x",        # 0 = pri vlastnej pálke, 1 = pri súperovi
    "ball_y",
    "ball_vx",       # kladné = lopta letí od nás
    "ball_vy",
    "own_y",
    "opp_y",
    "dy_ball_own",   # ball_y - own_y
    "paddle_h",
]
OBS_DIM = len(FEATURE_NAMES)


@dataclass
class PongConfig:
    paddle_h: float = 0.18
    paddle_w: float = 0.015
    paddle_margin: float = 0.03
    paddle_speed: float = 0.018
    ball_r: float = 0.012
    ball_speed: float = 0.013
    ball_speed_max: float = 0.034
    speedup: float = 1.07
    max_bounce_angle: float = 0.95  # rad
    hit_reward: float = 0.1
    max_steps: int = 2000           # skrátenie príliš dlhej výmeny
    # randomizácia domény (len počas tréningu – regularizácia proti preučeniu)
    rand_paddle_h: float = 0.0      # ± relatívne
    rand_ball_speed: float = 0.0    # ± relatívne
    speed_scale: float = 1.0        # globálne zrýchlenie (OOD testy)

    def to_dict(self):
        return asdict(self)


def fold_y(y, r):
    """Odrazy od stien: premietne 'rovnú' trajektóriu späť do ihriska."""
    L = 1.0 - 2.0 * r
    m = np.mod(y - r, 2.0 * L)
    return r + np.where(m <= L, m, 2.0 * L - m)


class VecPong:
    def __init__(self, n: int, cfg: PongConfig | None = None, seed: int = 0):
        self.n = n
        self.cfg = cfg or PongConfig()
        self.rng = np.random.default_rng(seed)
        f = np.float32
        self.bx = np.zeros(n, f); self.by = np.zeros(n, f)
        self.vx = np.zeros(n, f); self.vy = np.zeros(n, f)
        self.speed = np.zeros(n, f)
        self.py = np.full((2, n), 0.5, f)       # stredy pálok
        self.ph = np.full((2, n), self.cfg.paddle_h, f)
        self.base_speed = np.zeros(n, f)
        self.steps = np.zeros(n, np.int32)
        self.score = np.zeros((2, n), np.int32)
        self.reset(np.ones(n, bool))

    # ------------------------------------------------------------------ reset
    def reset(self, mask: np.ndarray, reset_paddles: bool = False):
        idx = np.nonzero(mask)[0]
        if len(idx) == 0:
            return
        c, k = self.cfg, len(idx)
        bs = c.ball_speed * c.speed_scale * (1 + self.rng.uniform(-c.rand_ball_speed, c.rand_ball_speed, k))
        self.base_speed[idx] = bs
        self.speed[idx] = bs
        ang = self.rng.uniform(-0.5, 0.5, k)
        side = np.where(self.rng.random(k) < 0.5, -1.0, 1.0)
        self.vx[idx] = side * bs * np.cos(ang)
        self.vy[idx] = bs * np.sin(ang)
        self.bx[idx] = 0.5
        self.by[idx] = self.rng.uniform(0.3, 0.7, k)
        self.steps[idx] = 0
        for p in range(2):
            self.ph[p, idx] = c.paddle_h * (1 + self.rng.uniform(-c.rand_paddle_h, c.rand_paddle_h, k))
            if reset_paddles:
                self.py[p, idx] = 0.5

    # ------------------------------------------------------------- pozorovanie
    def obs(self, player: int) -> np.ndarray:
        c = self.cfg
        vmax = c.ball_speed_max * c.speed_scale
        if player == 0:
            bx, vx = self.bx, self.vx
        else:
            bx, vx = 1.0 - self.bx, -self.vx
        own, opp = self.py[player], self.py[1 - player]
        o = np.stack([
            bx, self.by, vx / vmax, self.vy / vmax, own, opp,
            self.by - own, self.ph[player] / 0.2,
        ], axis=1)
        return o.astype(np.float32)

    # ------------------------------------------------------------------- krok
    def step(self, a0: np.ndarray, a1: np.ndarray):
        """Vráti (reward[2,n], terminal[n], truncated[n], info)."""
        c, n = self.cfg, self.n
        sp = c.paddle_speed * c.speed_scale
        for p, a in ((0, a0), (1, a1)):
            self.py[p] += ACTION_DY[a] * sp
            half = self.ph[p] / 2
            np.clip(self.py[p], half, 1 - half, out=self.py[p])

        px, py_prev = self.bx.copy(), self.by.copy()
        self.bx += self.vx
        self.by += self.vy
        r = c.ball_r
        top, bot = self.by < r, self.by > 1 - r
        self.by[top] = 2 * r - self.by[top]
        self.by[bot] = 2 * (1 - r) - self.by[bot]
        self.vy[top | bot] *= -1
        wall_hit = top | bot

        rew = np.zeros((2, n), np.float32)
        hit = np.zeros((2, n), bool)
        face_l = c.paddle_margin + c.paddle_w / 2
        face_r = 1.0 - face_l
        for p in range(2):
            if p == 0:
                cross = (self.vx < 0) & (px - r >= face_l) & (self.bx - r < face_l)
                t = np.where(cross, (px - r - face_l) / np.maximum(px - self.bx, 1e-9), 0)
            else:
                cross = (self.vx > 0) & (px + r <= face_r) & (self.bx + r > face_r)
                t = np.where(cross, (face_r - px - r) / np.maximum(self.bx - px, 1e-9), 0)
            y_at = fold_y(py_prev + (self.by - py_prev) * t, r) if cross.any() else self.by
            ok = cross & (np.abs(y_at - self.py[p]) <= self.ph[p] / 2 + r)
            if ok.any():
                rel = np.clip((y_at[ok] - self.py[p][ok]) / (self.ph[p][ok] / 2 + r), -1, 1)
                ang = rel * c.max_bounce_angle
                s = np.minimum(self.speed[ok] * c.speedup, c.ball_speed_max * c.speed_scale)
                self.speed[ok] = s
                direction = 1.0 if p == 0 else -1.0
                self.vx[ok] = direction * s * np.cos(ang)
                self.vy[ok] = s * np.sin(ang)
                self.bx[ok] = (face_l + r) if p == 0 else (face_r - r)
                self.by[ok] = y_at[ok]
                hit[p] = ok
                rew[p][ok] += c.hit_reward

        scored_r = self.bx < 0      # pravý dal gól
        scored_l = self.bx > 1
        rew[0] += scored_l.astype(np.float32) - scored_r
        rew[1] += scored_r.astype(np.float32) - scored_l
        self.score[0] += scored_l
        self.score[1] += scored_r
        terminal = scored_l | scored_r
        self.steps += 1
        truncated = (~terminal) & (self.steps >= c.max_steps)
        info = {"hit": hit, "wall": wall_hit, "scorer": np.where(scored_l, 0, np.where(scored_r, 1, -1))}
        return rew, terminal, truncated, info


# ---------------------------------------------------------------- skriptovaní súperi
@dataclass
class BotParams:
    """Parametre skriptovaného súpera (vektory dĺžky n)."""
    move_prob: np.ndarray    # pravdepodobnosť, že sa v kroku pohne (simuluje pomalosť)
    noise: np.ndarray        # šum v odhade cieľa
    predict: np.ndarray      # bool – počíta presný dopad s odrazmi
    react_x: np.ndarray      # reaguje až keď je lopta bližšie než react_x
    deadzone: np.ndarray

    @staticmethod
    def sample(n, rng, move=(0.3, 0.85), noise=(0.0, 0.08), p_predict=0.3, react=(0.4, 1.0)):
        return BotParams(
            move_prob=rng.uniform(*move, n).astype(np.float32),
            noise=rng.uniform(*noise, n).astype(np.float32),
            predict=rng.random(n) < p_predict,
            react_x=rng.uniform(*react, n).astype(np.float32),
            deadzone=rng.uniform(0.01, 0.04, n).astype(np.float32),
        )

    @staticmethod
    def fixed(n, move, noise, predict, react=1.0, deadzone=0.02):
        f = lambda v: np.full(n, v, np.float32)
        return BotParams(f(move), f(noise), np.full(n, predict), f(react), f(deadzone))


def bot_action(obs: np.ndarray, bp: BotParams, rng, cfg: PongConfig) -> np.ndarray:
    """Heuristický hráč pracujúci nad zrkadleným pozorovaním (vlastná pálka vľavo)."""
    bx, by, vx, vy, own = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3], obs[:, 4]
    face = cfg.paddle_margin + cfg.paddle_w / 2
    coming = vx < 0
    t = np.where(coming, (bx - face) / np.maximum(-vx, 1e-6), 0.0)
    intercept = fold_y(by + vy * t, cfg.ball_r)
    target = np.where(bp.predict, intercept, by)
    target = np.where(coming & (bx < bp.react_x), target, 0.5)
    target = target + rng.normal(0, 1, len(obs)) * bp.noise
    diff = target - own
    a = np.where(diff < -bp.deadzone, 1, np.where(diff > bp.deadzone, 2, 0))
    lazy = rng.random(len(obs)) > bp.move_prob
    a[lazy] = 0
    return a.astype(np.int64)
