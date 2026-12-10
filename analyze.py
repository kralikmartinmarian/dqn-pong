"""Výskumná analýza natrénovaných sietí -> results/ (grafy, tabuľky, summary.json).

    python analyze.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dqn_pong.env import VecPong, PongConfig, BotParams, bot_action, FEATURE_NAMES, ACTION_NAMES
from dqn_pong.model import load_checkpoint
from dqn_pong.evaluate import run_suite, head_to_head

OUT = Path("results"); FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COL = {"novice": "#e8833a", "expert": "#3a7fe8"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def learning_curves(summary):
    logs = {n: pd.read_csv(f"runs/{n}/log.csv") for n in ("novice", "expert")}
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    panels = [("val_mean", "Validation win rate (held-out opponents)"), ("train_winrate", "Training win rate"),
              ("val_q_bias", "Q overestimation (predicted − realised return)"), ("loss", "Huber TD loss"),
              ("mean_q", "Mean Q (replay batch)"), ("weight_norm", "L2 weight norm")]
    for a, (c, t) in zip(ax.flat, panels):
        for n, d in logs.items():
            a.plot(d["step"] / 1e6, d[c], label=n, color=COL[n], lw=1.6)
        a.set_title(t); a.set_xlabel("environment steps (M)")
    e = logs["expert"]
    sp = e[e["selfplay"] == True]
    if len(sp):
        ax[0, 0].axvline(sp["step"].iloc[0] / 1e6, ls="--", c="gray", lw=1)
        ax[0, 0].text(sp["step"].iloc[0] / 1e6, 0.92, " self-play", color="gray")
    best = e["val_mean"].idxmax()
    ax[0, 0].scatter([e["step"][best] / 1e6], [e["val_mean"][best]], c="k", zorder=5, s=20, label="best (val)")
    ax[0, 0].legend(loc="lower right")
    # generalizačná medzera
    fig.tight_layout(); fig.savefig(FIG / "learning_curves.png"); plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 3.5))
    for n, d in logs.items():
        a.plot(d["step"] / 1e6, d["train_winrate"] - d["val_mean"], color=COL[n], label=n)
    a.axhline(0, c="k", lw=0.8)
    a.set_title("Generalisation gap (train − validation)"); a.set_xlabel("environment steps (M)"); a.legend()
    fig.tight_layout(); fig.savefig(FIG / "generalization_gap.png"); plt.close(fig)
    summary["training"] = {n: {"steps": int(d["step"].iloc[-1]), "minutes": float(d["time"].iloc[-1] / 60),
                               "best_val": float(d["val_mean"].max()),
                               "best_step": int(d["step"][d["val_mean"].idxmax()]),
                               "final_val": float(d["val_mean"].iloc[-1])} for n, d in logs.items()}


def test_suite(nets, summary):
    rows = {}
    for n, net in nets.items():
        r = run_suite(net, DEV, "test", seed=999, steps=4000)
        rows[n] = {k: v["winrate"] for k, v in r.items() if isinstance(v, dict)}
        rows[n]["PRIEMER"] = r["mean_winrate"]
        rows[n + "_rally"] = {k: v["hits_per_point"] for k, v in r.items() if isinstance(v, dict)}
        rows[n + "_qbias"] = {k: v["q_bias"] for k, v in r.items() if isinstance(v, dict)}
    summary["test_suite"] = rows
    df = pd.DataFrame({k: v for k, v in rows.items() if not k.endswith(("_rally", "_qbias"))})
    fig, a = plt.subplots(figsize=(8, 3.6))
    df.drop("PRIEMER").plot.bar(ax=a, color=[COL.get(c.split("_")[0], "#888") for c in df.columns])
    a.set_ylabel("point win rate"); a.set_title("Test suite (opponents unseen during training)")
    plt.xticks(rotation=20, ha="right"); fig.tight_layout(); fig.savefig(FIG / "test_suite.png"); plt.close(fig)
    return df


def tournament(nets, summary):
    a = head_to_head(nets["expert"], nets["novice"], DEV)
    b = head_to_head(nets["novice"], nets["expert"], DEV)
    exp_wr = (a["a_winrate"] * a["points"] + (1 - b["a_winrate"]) * b["points"]) / (a["points"] + b["points"])
    summary["head_to_head"] = {"expert_point_winrate": exp_wr, "points": a["points"] + b["points"],
                               "expert_left": a["a_winrate"], "expert_right": 1 - b["a_winrate"]}
    # vývoj expertovej sily počas tréningu proti finálnemu novicovi
    cks = sorted(Path("runs/expert/checkpoints").glob("step_*.pt"))
    sel = cks[:: max(1, len(cks) // 16)] + [cks[-1]]
    xs, ys = [], []
    for p in sel:
        net, ck = load_checkpoint(p, DEV)
        r = head_to_head(net, nets["novice"], DEV, n_envs=32, steps=2000)
        xs.append(ck["step"] / 1e6); ys.append(r["a_winrate"])
    nov_steps = summary["training"]["novice"]["steps"] / 1e6
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(xs, ys, "o-", color=COL["expert"])
    ax.axhline(0.5, c="gray", ls="--", lw=1); ax.axvline(nov_steps, c=COL["novice"], ls=":", lw=1.5)
    ax.text(nov_steps, 0.05, " novice training budget", color=COL["novice"])
    ax.set_title("Expert checkpoints vs. final novice"); ax.set_xlabel("expert environment steps (M)")
    ax.set_ylabel("expert point win rate"); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG / "expert_vs_novice_progress.png"); plt.close(fig)
    summary["expert_progress"] = list(zip(xs, ys))


def grid_obs(ball_x, ball_y, vx, vy, own_y, opp_y=0.5, ph=0.18):
    o = np.stack(np.broadcast_arrays(ball_x, ball_y, vx, vy, own_y, opp_y, ball_y - own_y, ph / 0.2), -1)
    return torch.as_tensor(o.reshape(-1, 8).astype(np.float32), device=DEV)


@torch.no_grad()
def landscapes(nets):
    g = 80
    xs, ys = np.meshgrid(np.linspace(0.05, 0.95, g), np.linspace(0.02, 0.98, g))
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for r, (n, net) in enumerate(nets.items()):
        for c, (vx, ttl) in enumerate([(-0.6, "ball approaching"), (0.6, "ball receding")]):
            q, *_ , v, _ = net.internals(grid_obs(xs, ys, vx, 0.2, 0.5))
            im = ax[r, c].imshow(v.cpu().numpy().reshape(g, g), extent=(0.05, 0.95, 0.98, 0.02), cmap="RdYlGn", aspect="auto")
            ax[r, c].set_title(f"{n}: V(s), {ttl}"); ax[r, c].set_xlabel("ball_x (0 = own paddle)"); ax[r, c].set_ylabel("ball_y")
            plt.colorbar(im, ax=ax[r, c])
        # mapa politiky: lopta blízko, akcia podľa (ball_y, own_y)
        by, oy = np.meshgrid(np.linspace(0.02, 0.98, g), np.linspace(0.09, 0.91, g))
        q = net(grid_obs(0.25, by, -0.6, 0.0, oy)).argmax(1).cpu().numpy().reshape(g, g)
        ax[r, 2].imshow(q, extent=(0.02, 0.98, 0.91, 0.09), cmap=matplotlib.colors.ListedColormap(["#ddd", "#3a7fe8", "#e8833a"]),
                        aspect="auto", vmin=0, vmax=2)
        ax[r, 2].plot([0.02, 0.98], [0.02, 0.98], "k--", lw=0.8)
        ax[r, 2].set_title(f"{n}: greedy policy")
        ax[r, 2].set_xlabel("ball_y"); ax[r, 2].set_ylabel("own_y")
    fig.tight_layout(); fig.savefig(FIG / "value_and_policy_maps.png"); plt.close(fig)


def collect_states(net, steps=3000, n=16, seed=5):
    env = VecPong(n, PongConfig(), seed=seed); rng = np.random.default_rng(seed)
    bp = BotParams.sample(n, rng)
    S = []
    for _ in range(steps):
        o = env.obs(0); S.append(o)
        with torch.no_grad():
            a = net(torch.as_tensor(o, device=DEV)).argmax(1).cpu().numpy()
        _, term, trunc, _ = env.step(a, bot_action(env.obs(1), bp, rng, env.cfg))
        env.reset(term | trunc)
    return np.concatenate(S)


def internals_analysis(nets, summary):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    sal_all, dead = {}, {}
    for i, (n, net) in enumerate(nets.items()):
        S = collect_states(net)
        x = torch.tensor(S, device=DEV, requires_grad=True)
        q, h1, h2, v, adv = net.internals(x)
        q.max(1).values.sum().backward()
        sal = x.grad.abs().mean(0).cpu().numpy()
        sal_all[n] = (sal / sal.sum()).tolist()
        dead[n] = {"h1": float((h1.detach() <= 0).all(0).float().mean()),
                   "h2": float((h2.detach() <= 0).all(0).float().mean()),
                   "h2_mean_active": float((h2.detach() > 0).float().mean())}
        # PCA h2
        H = h2.detach().cpu().numpy(); H = H - H.mean(0)
        U, Sv, Vt = np.linalg.svd(H[::5], full_matrices=False)
        P = H[::5] @ Vt[:2].T
        evr = (Sv ** 2 / (Sv ** 2).sum())[:2]
        coming = S[::5, 2] < 0
        ax[1 + i].scatter(P[:, 0], P[:, 1], c=np.where(coming, S[::5, 1] - S[::5, 4], np.nan), cmap="coolwarm", s=2, vmin=-0.5, vmax=0.5)
        ax[1 + i].scatter(P[~coming, 0], P[~coming, 1], c="#bbb", s=1, alpha=0.3)
        ax[1 + i].set_title(f"{n}: PCA h2 (PC1 {evr[0]:.0%}, PC2 {evr[1]:.0%})\ncolour = ball_y − own_y (ball approaching; grey = receding)")
        dead[n]["pca_evr"] = evr.tolist()
    xx = np.arange(len(FEATURE_NAMES))
    for k, (n, s) in enumerate(sal_all.items()):
        ax[0].bar(xx + (k - 0.5) * 0.4, s, 0.4, color=COL[n], label=n)
    ax[0].set_xticks(xx, FEATURE_NAMES, rotation=40, ha="right"); ax[0].legend()
    ax[0].set_title("Relative input saliency |∂max Q/∂x|")
    fig.tight_layout(); fig.savefig(FIG / "internals_saliency_pca.png"); plt.close(fig)
    summary["saliency"] = {n: dict(zip(FEATURE_NAMES, s)) for n, s in sal_all.items()}
    summary["neurons"] = dead


def latency(summary):
    from dqn_pong.inference import OnnxPolicy
    res = {}
    o = np.random.rand(8).astype(np.float32)
    for b in ("cuda", "tensorrt", "npu", "ov-gpu", "cpu"):
        try:
            p = OnnxPolicy("models/expert.onnx", b)
            for _ in range(50): p(o)
            t = time.perf_counter()
            for _ in range(500): p(o)
            res[b] = {"ms": (time.perf_counter() - t) / 500 * 1e3, "device": p.device_desc}
        except Exception as e:
            res[b] = {"error": str(e)[:120]}
    summary["latency_ms_batch9"] = res


def main():
    t0 = time.time()
    summary = {"device": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"}
    learning_curves(summary)
    nets = {n: load_checkpoint(f"runs/{n}/best.pt", DEV)[0] for n in ("novice", "expert")}
    df = test_suite(nets, summary)
    tournament(nets, summary)
    landscapes(nets)
    internals_analysis(nets, summary)
    if Path("models/expert.onnx").exists():
        latency(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "results.md", "w", encoding="utf-8") as f:
        f.write("# Výsledky\n\n## Testovacia sada (podiel vyhratých bodov)\n\n")
        f.write(df.to_markdown(floatfmt=".3f") + "\n\n")
        f.write(f"## Expert vs Novic\n\n{json.dumps(summary['head_to_head'], indent=2)}\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:4000])
    print(f"hotovo za {(time.time() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
