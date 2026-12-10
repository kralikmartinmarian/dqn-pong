"""Pong arena: DQN vs DQN, človek vs DQN a pohľad dovnútra siete.

    python play.py                 # auto backend (CUDA -> NPU -> CPU)
    python play.py --backend npu   # siete bežia na Intel NPU cez OpenVINO
    python play.py --backend cuda

Ovládanie:
    1  Expert (vľavo) vs Novic (vpravo)      2  Človek vs Expert
    3  Človek vs Novic                       4  Novic vs Expert (vymenené strany)
    W/S alebo šípky – pálka človeka (vľavo)
    TAB – ktorú sieť zobraziť   V – panel siete   T – predikovaná dráha lopty
    P – pauza   . – krok po krôčku   +/- – rýchlosť   R – nová hra   ESC – koniec
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import pygame

from dqn_pong.env import VecPong, PongConfig, FEATURE_NAMES, ACTION_NAMES, fold_y
from dqn_pong.inference import OnnxPolicy

W, H = 1440, 800
FX, FY, FW, FH = 20, 80, 860, 640      # herné pole
PX = FX + FW + 20                       # panel siete
WIN_SCORE = 11
LANG = "sk"   # --lang en prepne popisky do angličtiny


def L(sk, en):
    return en if LANG == "en" else sk

BG = (14, 16, 22); FG = (225, 230, 240); DIM = (110, 118, 135)
C_L = (80, 170, 255); C_R = (255, 140, 80); POS = (90, 220, 140); NEG = (240, 90, 100)


def lerp_col(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Player:
    def __init__(self, kind, policy=None):
        self.kind, self.policy = kind, policy   # kind: "human" | "ai"
        self.label = L("Človek", "Human") if kind == "human" else policy.name.capitalize()
        self.out = None


class Arena:
    def __init__(self, models: dict, backend: str):
        pygame.init()
        pygame.display.set_caption("DQN Pong – arena a pohľad do siete")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.f = pygame.font.SysFont("consolas", 15)
        self.fs = pygame.font.SysFont("consolas", 12)
        self.fb = pygame.font.SysFont("consolas", 40, bold=True)
        self.pol = {k: OnnxPolicy(p, backend) for k, p in models.items()}
        self.w = {k: dict(np.load(Path(p).with_suffix(".weights.npz"))) for k, p in models.items()}
        for k, p in self.pol.items():
            print(f"{k}: {p.device_desc}")
        self.cfg = PongConfig()
        self.speed, self.paused, self.show_panel, self.show_traj = 1, False, True, True
        self.inspect = 1
        self.set_mode(1)

    # ------------------------------------------------------------------ hra
    def set_mode(self, m):
        self.mode = m
        P = lambda k: Player("ai", self.pol[k])
        self.players = {1: [P("expert"), P("novice")], 2: [Player("human"), P("expert")],
                        3: [Player("human"), P("novice")], 4: [P("novice"), P("expert")]}[m]
        self.inspect = 1 if self.players[0].kind == "human" else self.inspect
        self.new_game()

    def new_game(self):
        self.env = VecPong(1, self.cfg, seed=np.random.randint(1 << 30))
        self.env.reset(np.ones(1, bool), reset_paddles=True)
        self.hist = collections.deque(maxlen=360)   # (value, qgap, event)
        self.winner = None
        self.flash = 0

    def human_action(self):
        k = pygame.key.get_pressed()
        if k[pygame.K_w] or k[pygame.K_UP]:
            return 1
        if k[pygame.K_s] or k[pygame.K_DOWN]:
            return 2
        return 0

    def tick(self):
        acts = []
        for side, pl in enumerate(self.players):
            if pl.kind == "human":
                acts.append(self.human_action()); pl.out = None
            else:
                pl.out = pl.policy(self.env.obs(side)[0])
                acts.append(pl.out["action"])
        rew, term, trunc, info = self.env.step(np.array([acts[0]]), np.array([acts[1]]))
        ev = "goal" if term[0] else "hit" if info["hit"][:, 0].any() else "wall" if info["wall"][0] else None
        out = self.players[self.inspect].out
        if out is not None:
            srt = np.sort(out["q"])
            self.hist.append((out["value"], srt[-1] - srt[-2], ev))
        if term[0] or trunc[0]:
            self.flash = 20
            self.env.reset(np.ones(1, bool))
            if self.env.score.max() >= WIN_SCORE:
                self.winner = int(np.argmax(self.env.score[:, 0]))

    # ---------------------------------------------------------------- kreslenie
    def to_px(self, x, y):
        return int(FX + x * FW), int(FY + y * FH)

    def draw_field(self):
        s, e, c = self.screen, self.env, self.cfg
        pygame.draw.rect(s, (22, 26, 36), (FX, FY, FW, FH))
        pygame.draw.rect(s, (60, 66, 84), (FX, FY, FW, FH), 2)
        for y in range(FY, FY + FH, 24):
            pygame.draw.line(s, (45, 50, 66), (FX + FW // 2, y), (FX + FW // 2, y + 12), 2)
        for p, col in ((0, C_L), (1, C_R)):
            x = c.paddle_margin if p == 0 else 1 - c.paddle_margin
            h = e.ph[p, 0]
            out = self.players[p].out
            if out is not None and out["action"] != 0:   # "zámer" siete
                d = -1 if out["action"] == 1 else 1
                x0, y0 = self.to_px(x, e.py[p, 0] + d * h / 2)
                pygame.draw.polygon(s, col, [(x0 - 6, y0), (x0 + 6, y0), (x0, y0 + d * 10)])
            r = pygame.Rect(0, 0, max(4, int(c.paddle_w * FW)), int(h * FH))
            r.center = self.to_px(x, e.py[p, 0])
            pygame.draw.rect(s, col, r, border_radius=3)
        bx, by, vx, vy = e.bx[0], e.by[0], e.vx[0], e.vy[0]
        if self.show_traj and abs(vx) > 1e-6:
            face = c.paddle_margin + c.paddle_w / 2
            tx = face if vx < 0 else 1 - face
            n = 24
            ts = np.linspace(0, (tx - bx) / vx, n)
            ys = fold_y(by + vy * ts, c.ball_r)
            for i in range(0, n, 2):
                pygame.draw.circle(s, (70, 78, 100), self.to_px(bx + vx * ts[i], ys[i]), 2)
        pygame.draw.circle(s, (255, 255, 255), self.to_px(bx, by), int(c.ball_r * FH))
        sc = self.fb.render(f"{e.score[0, 0]}   {e.score[1, 0]}", True, FG)
        s.blit(sc, sc.get_rect(center=(FX + FW // 2, 45)))
        for p, col, al in ((0, C_L, "left"), (1, C_R, "right")):
            pl = self.players[p]
            t = self.f.render(pl.label + (f"  [{pl.policy.backend}]" if pl.policy else "  (W/S)"), True, col)
            s.blit(t, (FX, 40) if p == 0 else (FX + FW - t.get_width(), 40))
        if self.flash:
            self.flash -= 1
            pygame.draw.rect(s, (255, 255, 255), (FX, FY, FW, FH), 4)
        if self.winner is not None:
            t = self.fb.render(L("Vyhral: ", "Winner: ") + f"{self.players[self.winner].label}  " + L("(R = nová hra)", "(R = new game)"), True, FG)
            s.blit(t, t.get_rect(center=(FX + FW // 2, FY + FH // 2)))
        help_ = L("1 AIvsAI  2 Ty vs Expert  3 Ty vs Novic  4 vymeň strany | TAB sieť  V panel  T dráha  P pauza  +/- rýchlosť  R reset", "1 AI vs AI  2 You vs Expert  3 You vs Novice  4 swap sides | TAB network  V panel  T trajectory  P pause  +/- speed  R reset")
        s.blit(self.fs.render(help_, True, DIM), (FX, FY + FH + 12))
        s.blit(self.fs.render(L("rýchlosť", "speed") + f" x{self.speed}" + (L("  PAUZA", "  PAUSED") if self.paused else ""), True, DIM), (FX, FY + FH + 30))

    def bar(self, x, y, w, h, v, vmax=1.0, signed=True):
        pygame.draw.rect(self.screen, (34, 38, 50), (x, y, w, h))
        if signed:
            mid = x + w // 2
            L = int(min(abs(v) / vmax, 1) * w / 2)
            pygame.draw.rect(self.screen, POS if v >= 0 else NEG, (mid if v >= 0 else mid - L, y, L, h))
            pygame.draw.line(self.screen, DIM, (mid, y), (mid, y + h))
        else:
            pygame.draw.rect(self.screen, POS, (x, y, int(min(max(v, 0) / vmax, 1) * w), h))

    def draw_panel(self):
        s = self.screen
        pl = self.players[self.inspect]
        col = C_L if self.inspect == 0 else C_R
        if pl.out is None:
            s.blit(self.f.render(L("Človek – nie je čo zobraziť (TAB)", "Human – nothing to inspect (TAB)"), True, DIM), (PX, FY))
            return
        o, wts = pl.out, self.w[pl.policy.name]
        s.blit(self.f.render(L("Sieť: ", "Network: ") + f"{pl.label} (" + (L("vľavo", "left") if self.inspect == 0 else L("vpravo", "right")) + ")", True, col), (PX, 20))
        s.blit(self.fs.render(pl.policy.device_desc, True, DIM), (PX, 42))
        obs = self.env.obs(self.inspect)[0]

        # --- graf siete: vstupy -> top h1 -> top h2 -> V/A -> Q
        gx, gy, gh = PX, 70, 330
        xs = [gx + 95, gx + 195, gx + 295, gx + 395]
        k = 12
        i1 = np.argsort(-o["h1"])[:k]; i2 = np.argsort(-o["h2"])[:k]
        y_in = [gy + 10 + i * (gh - 20) / (len(obs) - 1) for i in range(len(obs))]
        y1 = [gy + 10 + i * (gh - 20) / (k - 1) for i in range(k)]
        y_out = [gy + 60 + i * 70 for i in range(3)]
        W1, W2, WA = wts["l1.weight"], wts["l2.weight"], wts["adv.weight"]

        def edges(ys_a, xa, acts_a, ys_b, xb, wmat, ia, ib):
            contrib = wmat[np.ix_(ib, ia)] * acts_a[None, :]
            m = np.abs(contrib).max() + 1e-6
            for bi in range(len(ib)):
                for ai in range(len(ia)):
                    c = contrib[bi, ai] / m
                    if abs(c) < 0.15:
                        continue
                    base = POS if c > 0 else NEG
                    pygame.draw.line(s, lerp_col((30, 34, 46), base, abs(c)), (xa, ys_a[ai]), (xb, ys_b[bi]), 1 + int(abs(c) * 2))

        edges(y_in, xs[0], obs, y1, xs[1], W1, np.arange(len(obs)), i1)
        edges(y1, xs[1], o["h1"][i1], y1, xs[2], W2, i1, i2)
        edges(y1, xs[2], o["h2"][i2], y_out, xs[3], WA, i2, np.arange(3))
        for i, name in enumerate(FEATURE_NAMES):
            v = obs[i]
            pygame.draw.circle(s, lerp_col((40, 44, 60), (200, 210, 255), abs(v)), (xs[0], y_in[i]), 7)
            t = self.fs.render(name, True, FG)
            s.blit(t, (xs[0] - 12 - t.get_width(), y_in[i] - 7))
        for xs_i, acts, idx in ((xs[1], o["h1"], i1), (xs[2], o["h2"], i2)):
            m = acts.max() + 1e-6
            for j, n in enumerate(idx):
                pygame.draw.circle(s, lerp_col((40, 44, 60), (255, 220, 90), acts[n] / m), (xs_i, y1[j]), 7)
        s.blit(self.fs.render(f"h1 top{k}/{len(o['h1'])}", True, DIM), (xs[1] - 35, gy - 12))
        s.blit(self.fs.render(f"h2 top{k}/{len(o['h2'])}", True, DIM), (xs[2] - 35, gy - 12))
        qmin, qmax = o["q"].min(), o["q"].max()
        for a in range(3):
            chosen = a == o["action"]
            pygame.draw.circle(s, col if chosen else (70, 76, 96), (xs[3], y_out[a]), 11 if chosen else 8)
            s.blit(self.f.render(f"{ACTION_NAMES[a]:<4} Q={o['q'][a]:+.3f}", True, FG if chosen else DIM),
                   (xs[3] + 16, y_out[a] - 8))
        s.blit(self.f.render(f"V(s) = {o['value']:+.3f}", True, FG), (xs[3] - 10, gy + 270))
        s.blit(self.fs.render(L("istota", "margin") + f" Q1-Q2 = {np.sort(o['q'])[-1] - np.sort(o['q'])[-2]:.4f}", True, DIM), (xs[3] - 10, gy + 292))

        # --- vstupy + saliency
        y = gy + gh + 20
        s.blit(self.f.render(L("Vstup  |  citlivosť siete (∂Q/∂vstup)", "Input  |  saliency (∂Q/∂input)"), True, FG), (PX, y)); y += 22
        sal = o["saliency"]; sm = np.abs(sal).max() + 1e-6
        for i, name in enumerate(FEATURE_NAMES):
            s.blit(self.fs.render(f"{name:<12}{obs[i]:+.2f}", True, FG), (PX, y))
            self.bar(PX + 130, y + 2, 140, 10, obs[i], 1.0)
            self.bar(PX + 290, y + 2, 200, 10, sal[i], sm)
            y += 17

        # --- hidden layers mapy aktivácií
        y += 8
        for lab, acts in (("h1", o["h1"]), ("h2", o["h2"])):
            s.blit(self.fs.render(lab, True, DIM), (PX, y + 10))
            m = acts.max() + 1e-6
            cols = 32
            for j, v in enumerate(acts):
                r, c = divmod(j, cols)
                pygame.draw.rect(s, lerp_col((30, 34, 46), (255, 220, 90), v / m), (PX + 25 + c * 14, y + r * 9, 12, 7))
            y += (len(acts) // cols) * 9 + 6

        # --- časová os V(s) a istoty s udalosťami
        y += 6
        gw, gh2 = 480, 70
        pygame.draw.rect(s, (22, 26, 36), (PX, y, gw, gh2))
        s.blit(self.fs.render(L("V(s) v čase  | zelená=odpal  sivá=stena  červená=gól", "V(s) over time  | green=hit  grey=wall  red=goal"), True, DIM), (PX, y - 14))
        if len(self.hist) > 2:
            vals = np.array([h[0] for h in self.hist])
            lo, hi = min(vals.min(), -0.1), max(vals.max(), 0.1)
            n = len(self.hist)
            pts = []
            for i, (v, g, ev) in enumerate(self.hist):
                xx = PX + int(i / (self.hist.maxlen - 1) * gw)
                if ev:
                    c = {"hit": POS, "wall": DIM, "goal": NEG}[ev]
                    pygame.draw.line(s, c, (xx, y), (xx, y + gh2))
                pts.append((xx, y + gh2 - int((v - lo) / (hi - lo) * gh2)))
            pygame.draw.lines(s, col, False, pts, 2)

    def run(self):
        step_once = False
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    pygame.quit(); return
                if ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                        self.set_mode(ev.key - pygame.K_0)
                    elif ev.key == pygame.K_TAB:
                        self.inspect = 1 - self.inspect; self.hist.clear()
                    elif ev.key == pygame.K_v: self.show_panel = not self.show_panel
                    elif ev.key == pygame.K_t: self.show_traj = not self.show_traj
                    elif ev.key == pygame.K_p: self.paused = not self.paused
                    elif ev.key == pygame.K_PERIOD: step_once = True
                    elif ev.key == pygame.K_r: self.new_game()
                    elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS): self.speed = min(8, self.speed + 1)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS): self.speed = max(1, self.speed - 1)
            if self.winner is None and (not self.paused or step_once):
                for _ in range(1 if step_once else self.speed):
                    self.tick()
                    if self.winner is not None:
                        break
                step_once = False
            self.screen.fill(BG)
            self.draw_field()
            if self.show_panel:
                self.draw_panel()
            pygame.display.flip()
            self.clock.tick(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "tensorrt", "npu", "ov-gpu", "cpu"])
    ap.add_argument("--models", default="models")
    ap.add_argument("--lang", default="sk", choices=["sk", "en"])
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    models = {k: Path(a.models) / f"{k}.onnx" for k in ("expert", "novice")}
    for p in models.values():
        if not p.exists():
            sys.exit(f"Chýba {p} – najprv natrénuj siete a spusti export_onnx.py")
    Arena(models, a.backend).run()


if __name__ == "__main__":
    main()
