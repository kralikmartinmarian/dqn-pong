"""Tréning jednej DQN siete (spúšťa sa samostatne pre každú sieť).

Príklady:
    python train.py --agent novice
    python train.py --agent expert

Techniky: Double DQN, Dueling architektúra, LayerNorm, Huber loss, soft target update,
replay buffer priamo na GPU. Ochrana pred preučením: randomizácia domény, šum na vstupe,
rôznorodí súperi (+ self-play pool), AdamW weight decay, orezanie gradientu,
oddelená validačná sada súperov mimo tréningovej distribúcie, early stopping
a ukladanie najlepšieho modelu podľa validácie (nie podľa tréningu).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dqn_pong.env import VecPong, PongConfig, BotParams, bot_action, OBS_DIM, N_ACTIONS
from dqn_pong.model import DuelingQNet
from dqn_pong.evaluate import run_suite

PRESETS = {
    # Slabší hráč: rovnaká architektúra, ale výrazne kratší tréning a žiadny self-play.
    "novice": dict(total_steps=175_000, eps_fraction=0.6, self_play_from=None,
                   eval_every=12_500, patience=None),
    # Silnejší hráč: dlhý tréning + self-play proti zmrazeným kópiám seba.
    "expert": dict(total_steps=4_000_000, eps_fraction=0.1, self_play_from=0.3,
                   eval_every=100_000, patience=15),
}

COMMON = dict(
    n_envs=32, hidden=(128, 128), lr=3e-4, weight_decay=1e-4, gamma=0.99, batch=512,
    buffer=600_000, learning_starts=20_000, updates_per_iter=8, tau=0.005,
    eps_start=1.0, eps_end=0.02, grad_clip=10.0, obs_noise=0.01,
    rand_paddle_h=0.15, rand_ball_speed=0.15, snapshot_prob=0.5, snapshot_pool=8,
    eval_steps=3000,
)


class GPUReplay:
    def __init__(self, cap, device):
        self.cap, self.device, self.i, self.full = cap, device, 0, False
        self.o = torch.zeros((cap, OBS_DIM), device=device)
        self.o2 = torch.zeros((cap, OBS_DIM), device=device)
        self.a = torch.zeros(cap, dtype=torch.long, device=device)
        self.r = torch.zeros(cap, device=device)
        self.d = torch.zeros(cap, device=device)

    def add(self, o, a, r, o2, d):
        n = len(o)
        idx = (torch.arange(n, device=self.device) + self.i) % self.cap
        self.o[idx] = torch.as_tensor(o, device=self.device)
        self.o2[idx] = torch.as_tensor(o2, device=self.device)
        self.a[idx] = torch.as_tensor(a, device=self.device)
        self.r[idx] = torch.as_tensor(r, device=self.device)
        self.d[idx] = torch.as_tensor(d, dtype=torch.float32, device=self.device)
        self.i = (self.i + n) % self.cap
        self.full |= self.i < n

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, b):
        idx = torch.randint(0, len(self), (b,), device=self.device)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]


def save(path, net, cfg, step, metrics):
    torch.save({"model": net.state_dict(), "hidden": list(cfg["hidden"]), "step": step,
                "config": cfg, "metrics": metrics}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=list(PRESETS))
    ap.add_argument("--steps", type=int, help="prepíše total_steps")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = {**COMMON, **PRESETS[args.agent], "agent": args.agent}
    if args.steps:
        cfg["total_steps"] = args.steps
    cfg["seed"] = args.seed if args.seed is not None else {"novice": 1, "expert": 2}[args.agent]
    dev = torch.device(args.device)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    out = Path("runs") / args.agent
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[{args.agent}] zariadenie: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")

    pcfg = PongConfig(rand_paddle_h=cfg["rand_paddle_h"], rand_ball_speed=cfg["rand_ball_speed"])
    N = cfg["n_envs"]
    env = VecPong(N, pcfg, seed=cfg["seed"])
    bots = BotParams.sample(N, rng)

    net = DuelingQNet(hidden=cfg["hidden"]).to(dev)
    tgt = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    buf = GPUReplay(cfg["buffer"], dev)
    pool: list[DuelingQNet] = []
    snap_mask = np.zeros(N, bool)
    snap_net = None

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "time", "eps", "loss", "mean_q", "grad_norm", "weight_norm",
                  "train_winrate", "val_mean", "val_tracker", "val_predictor", "val_fastball",
                  "val_q_bias", "hits_per_point", "selfplay", "lr"])

    total, eps_steps = cfg["total_steps"], cfg["eps_fraction"] * cfg["total_steps"]
    step, t0 = 0, time.time()
    best, since_best = -1.0, 0
    recent_won = recent_lost = 0
    losses, qs, gns = [], [], []
    next_eval = cfg["eval_every"]
    n_upd = 0

    while step < total:
        eps = max(cfg["eps_end"], cfg["eps_start"] - (cfg["eps_start"] - cfg["eps_end"]) * step / eps_steps)
        o0 = env.obs(0)
        o0n = o0 + rng.normal(0, cfg["obs_noise"], o0.shape).astype(np.float32)
        with torch.no_grad():
            a0 = net(torch.as_tensor(o0n, device=dev)).argmax(1).cpu().numpy()
        rnd = rng.random(N) < eps
        a0[rnd] = rng.integers(0, N_ACTIONS, rnd.sum())

        o1 = env.obs(1)
        a1 = bot_action(o1, bots, rng, pcfg)
        if snap_net is not None and snap_mask.any():
            with torch.no_grad():
                sa = snap_net(torch.as_tensor(o1[snap_mask], device=dev)).argmax(1).cpu().numpy()
            r5 = rng.random(len(sa)) < 0.05
            sa[r5] = rng.integers(0, N_ACTIONS, r5.sum())
            a1[snap_mask] = sa

        rew, term, trunc, info = env.step(a0, a1)
        o0_next = env.obs(0)
        buf.add(o0n, a0, rew[0], o0_next + rng.normal(0, cfg["obs_noise"], o0.shape).astype(np.float32), term)
        recent_won += int((info["scorer"] == 0).sum()); recent_lost += int((info["scorer"] == 1).sum())

        done = term | trunc
        if done.any():
            env.reset(done)
            # nový súper pre skončené hry (rôznorodosť = menej preučenia na jedného súpera)
            k = int(done.sum())
            nb = BotParams.sample(k, rng)
            for f in ("move_prob", "noise", "predict", "react_x", "deadzone"):
                getattr(bots, f)[done] = getattr(nb, f)
            sp_on = cfg["self_play_from"] is not None and step >= cfg["self_play_from"] * total and pool
            snap_mask[done] = (rng.random(k) < cfg["snapshot_prob"]) if sp_on else False
        step += N

        if len(buf) >= cfg["learning_starts"]:
            # kosínusový pokles LR na 10 % – stabilnejšia politika na konci tréningu
            lr = cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0))))
            for g in opt.param_groups:
                g["lr"] = lr
            for _ in range(cfg["updates_per_iter"]):
                o, a, r, o2, d = buf.sample(cfg["batch"])
                with torch.no_grad():
                    a2 = net(o2).argmax(1, keepdim=True)              # Double DQN: výber online sieťou
                    y = r + cfg["gamma"] * (1 - d) * tgt(o2).gather(1, a2).squeeze(1)
                q = net(o).gather(1, a.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
                opt.step()
                n_upd += 1
                with torch.no_grad():
                    for p, tp in zip(net.parameters(), tgt.parameters()):
                        tp.lerp_(p, cfg["tau"])
            losses.append(loss.item()); qs.append(q.mean().item()); gns.append(gn.item())

        if step >= next_eval or step >= total:
            next_eval += cfg["eval_every"]
            net.eval()
            val = run_suite(net, dev, "val", steps=cfg["eval_steps"])
            net.train()
            wn = math.sqrt(sum(float((p.detach() ** 2).sum()) for p in net.parameters()))
            tw = recent_won / max(recent_won + recent_lost, 1)
            recent_won = recent_lost = 0
            names = [k for k in val if k != "mean_winrate"]
            row = [step, round(time.time() - t0, 1), round(eps, 4),
                   np.mean(losses[-200:]) if losses else 0, np.mean(qs[-200:]) if qs else 0,
                   np.mean(gns[-200:]) if gns else 0, wn, tw, val["mean_winrate"],
                   val[names[0]]["winrate"], val[names[1]]["winrate"], val[names[2]]["winrate"],
                   np.mean([val[n]["q_bias"] for n in names]),
                   np.mean([val[n]["hits_per_point"] for n in names]), bool(snap_mask.any()),
                   opt.param_groups[0]["lr"]]
            log.writerow(row); log_f.flush()
            save(out / "checkpoints" / f"step_{step:08d}.pt", net, cfg, step, val)
            improved = val["mean_winrate"] > best + 1e-3
            if improved:
                best, since_best = val["mean_winrate"], 0
                save(out / "best_val.pt", net, cfg, step, val)
            else:
                since_best += 1
            print(f"[{args.agent}] {step:>9,} krokov | eps {eps:.3f} | loss {row[3]:.4f} | Q {row[4]:+.3f} | "
                  f"train {tw:.2f} | val {val['mean_winrate']:.3f} (best {best:.3f}) | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            # self-play pool
            snap = copy.deepcopy(net).eval()
            pool = (pool + [snap])[-cfg["snapshot_pool"]:]
            snap_net = pool[rng.integers(len(pool))]
            sp_start = (cfg["self_play_from"] or 0) * total
            if cfg["patience"] and step > max(eps_steps, sp_start) and since_best >= cfg["patience"]:
                print(f"[{args.agent}] early stopping – validácia sa nezlepšila {since_best}x po sebe.")
                break

    save(out / "last.pt", net, cfg, step, {})
    log_f.close()
    from select_model import select
    sel = select(args.agent, device=args.device)
    print(f"[{args.agent}] liga vybrala checkpoint z kroku {sel:,} -> runs/{args.agent}/best.pt")
    print(f"[{args.agent}] hotovo za {(time.time() - t0) / 60:.1f} min, najlepšia validácia {best:.3f}")


if __name__ == "__main__":
    main()
