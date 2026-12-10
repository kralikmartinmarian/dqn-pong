"""Publication-quality result figures (300 dpi, serif) from saved logs / summaries / checkpoints.

    python paper/make_result_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dqn_pong.env import FEATURE_NAMES  # noqa: E402
from dqn_pong.model import load_checkpoint  # noqa: E402

OUT = Path(__file__).parent / "figures"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NOV, EXP = "#d9822b", "#2f6db5"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.3,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
S2 = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
S1 = json.loads((ROOT / "runs_v1/results/summary.json").read_text(encoding="utf-8"))


def tag(ax, s):
    ax.set_title(f"({s[0]}) " + ax.get_title())


def learning():
    L = {n: pd.read_csv(ROOT / f"runs/{n}/log.csv") for n in ("novice", "expert")}
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.3))
    spec = [("val_mean", "Validation win rate"), ("train_winrate", "Training win rate"),
            ("val_q_bias", "Q overestimation"), ("loss", "Huber TD loss"),
            ("mean_q", "Mean Q (replay batch)"), ("weight_norm", r"$\ell_2$ norm of weights")]
    for k, (a, (c, t)) in enumerate(zip(ax.flat, spec)):
        for n, d in L.items():
            a.plot(d["step"] / 1e6, d[c], color=NOV if n == "novice" else EXP, label=n)
        a.set_title(t); tag(a, "abcdef"[k] + ")")
        if k >= 3:
            a.set_xlabel("environment steps (millions)")
    e = L["expert"]
    sp = 1.2  # self_play_from (0.3) x total_steps (4 M)
    for a in ax.flat:
        a.axvline(sp, color="grey", ls=":", lw=0.9)
    b = e["val_mean"].idxmax()
    ax[0, 0].scatter(e["step"][b] / 1e6, e["val_mean"][b], s=18, c="k", zorder=5, label="selected checkpoint")
    ax[0, 1].text(sp + 0.04, 0.03, "self-play starts", color="grey", fontsize=7.5)
    ax[1, 0].set_ylim(0, 0.004)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.savefig(OUT / "r_learning.png"); plt.close(fig)


def test_suite():
    ts = S2["test_suite"]
    names = [k for k in ts["novice"] if k != "PRIEMER"]
    ood = {"tracker_fast", "predictor_perfect", "predictor_small_paddle", "predictor_fast_ball", "sluggish_noisy"}
    y = np.arange(len(names))
    fig, a = plt.subplots(figsize=(3.4, 2.7))
    a.barh(y + 0.19, [ts["novice"][n] for n in names], 0.38, color=NOV, label="novice")
    a.barh(y - 0.19, [ts["expert"][n] for n in names], 0.38, color=EXP, label="expert")
    a.set_yticks(y, [n.replace("_", " ") + ("$^{\\dagger}$" if n in ood else "") for n in names])
    a.invert_yaxis(); a.set_xlim(0, 1); a.set_xlabel("point win rate"); a.grid(axis="y", alpha=0)
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(OUT / "r_test.png"); plt.close(fig)


def selection():
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
    for k, (S, run, title) in enumerate([(S1, "runs_v1", "Pilot run (v1): selection by validation only"),
                                         (S2, "runs", "Main run (v2): validation + league selection")]):
        a = ax[k]
        log = pd.read_csv(ROOT / run / "expert/log.csv")
        prog = np.array(S["expert_progress"])
        a.plot(log["step"] / 1e6, log["val_mean"], color="grey", lw=1.1, label="validation (scripted)")
        a.plot(prog[:, 0], prog[:, 1], "o-", color=EXP, ms=3, label="vs. final novice")
        b = log["val_mean"].idxmax()
        sel = log["step"][b] / 1e6
        a.axvline(sel, color="k", ls="--", lw=0.8)
        h = prog[np.argmin(np.abs(prog[:, 0] - sel)), 1]
        a.scatter([sel], [h], s=45, facecolors="none", edgecolors="crimson", lw=1.4, zorder=6)
        a.annotate(f"selected: {h:.2f}", (sel, h), xytext=(8, -14 if k == 0 else 8), textcoords="offset points",
                   color="crimson", fontsize=8)
        a.axhline(0.5, color="k", lw=0.5, alpha=0.4)
        a.set_title(title); a.set_xlabel("expert environment steps (millions)"); a.set_ylim(0, 1)
        tag(a, "ab"[k] + ")")
    ax[0].set_ylabel("win rate"); ax[1].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "r_selection.png"); plt.close(fig)


@torch.no_grad()
def maps(nets):
    def obs(bx, by, vx, vy, own):
        o = np.stack(np.broadcast_arrays(bx, by, vx, vy, own, 0.5, by - own, 0.9), -1)
        return torch.as_tensor(o.reshape(-1, 8).astype(np.float32), device=DEV)
    g = 120
    X, Y = np.meshgrid(np.linspace(0.05, 0.95, g), np.linspace(0.02, 0.98, g))
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4))
    for r, (n, net) in enumerate(nets.items()):
        for c, vx in enumerate((-0.6, 0.6)):
            v = net.internals(obs(X, Y, vx, 0.2, 0.5))[3].cpu().numpy().reshape(g, g)
            im = ax[r, c].imshow(v, extent=(0.05, 0.95, 0.98, 0.02), cmap="RdYlGn", aspect="auto")
            cb = plt.colorbar(im, ax=ax[r, c], fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=7)
            ax[r, c].set_title(f"{n}: $V(s)$, ball {'approaching' if vx < 0 else 'receding'}")
            ax[r, c].set_ylabel("ball $y$"); ax[r, c].grid(False)
        BY, OY = np.meshgrid(np.linspace(0.02, 0.98, g), np.linspace(0.09, 0.91, g))
        q = net(obs(0.25, BY, -0.6, 0.0, OY)).argmax(1).cpu().numpy().reshape(g, g)
        ax[r, 2].imshow(q, extent=(0.02, 0.98, 0.91, 0.09), aspect="auto", vmin=0, vmax=2,
                        cmap=matplotlib.colors.ListedColormap(["#d8d8d8", EXP, NOV]))
        ax[r, 2].plot([0.09, 0.91], [0.09, 0.91], "k--", lw=0.7)
        ax[r, 2].set_title(f"{n}: greedy action"); ax[r, 2].set_ylabel("own paddle $y$"); ax[r, 2].grid(False)
    for c, lab in enumerate(["ball $x$ (0 = own goal line)", "ball $x$ (0 = own goal line)", "ball $y$"]):
        ax[1, c].set_xlabel(lab)
    for k, a in enumerate(ax.flat):
        tag(a, "abcdef"[k] + ")")
    from matplotlib.patches import Patch
    ax[0, 2].legend(handles=[Patch(color="#d8d8d8", label="STAY"), Patch(color=EXP, label="UP"), Patch(color=NOV, label="DOWN")],
                    loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=7, handlelength=1)
    fig.tight_layout(w_pad=0.8, h_pad=1.4)
    fig.savefig(OUT / "r_maps.png"); plt.close(fig)


@torch.no_grad()
def internals(nets):
    from analyze import collect_states
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.6))
    fig.subplots_adjust(wspace=0.45)
    sal = S2["saliency"]
    x = np.arange(len(FEATURE_NAMES))
    ax[0].bar(x - 0.2, [sal["novice"][f] for f in FEATURE_NAMES], 0.4, color=NOV, label="novice")
    ax[0].bar(x + 0.2, [sal["expert"][f] for f in FEATURE_NAMES], 0.4, color=EXP, label="expert")
    ax[0].set_xticks(x, FEATURE_NAMES, rotation=50, ha="right", fontsize=7)
    ax[0].set_title("relative saliency\n" + r"$|\partial \max_a Q\,/\,\partial x_i|$"); ax[0].set_ylim(0, 0.215); ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper left"); tag(ax[0], "a)")
    for k, (n, net) in enumerate(nets.items()):
        S = collect_states(net)
        h2 = net.internals(torch.as_tensor(S, device=DEV))[2].cpu().numpy()[::5]
        H = h2 - h2.mean(0)
        _, sv, vt = np.linalg.svd(H, full_matrices=False)
        P = H @ vt[:2].T; evr = sv ** 2 / (sv ** 2).sum()
        sub = S[::5]; coming = sub[:, 2] < 0
        a = ax[1 + k]
        a.scatter(P[~coming, 0], P[~coming, 1], s=1, c="#c8c8c8", rasterized=True)
        sc = a.scatter(P[coming, 0], P[coming, 1], s=1.5, c=(sub[:, 1] - sub[:, 4])[coming], cmap="coolwarm",
                       vmin=-0.5, vmax=0.5, rasterized=True)
        a.set_title(f"{n}: PCA of $h_2$\n(explained variance {evr[0]:.0%} + {evr[1]:.0%})"); a.set_xlabel("PC1"); a.set_ylabel("PC2")
        tag(a, "bc"[k] + ")")
    cb = fig.colorbar(sc, ax=ax[1:], fraction=0.03, pad=0.02); cb.set_label("ball $y$ − own $y$", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(OUT / "r_internals.png"); plt.close(fig)


def numbers():
    ts = S2["test_suite"]
    for n in ("novice", "expert"):
        qb = ts[n + "_qbias"]; print(n, "mean test q-bias", round(float(np.mean(list(qb.values()))), 3))
    p, N = S2["head_to_head"]["expert_point_winrate"], S2["head_to_head"]["points"]
    z = 1.96; c = (p + z * z / (2 * N)) / (1 + z * z / N); h = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / (1 + z * z / N)
    print(f"h2h {p:.3f} Wilson 95% CI [{c - h:.3f}, {c + h:.3f}] n={N}")
    net = load_checkpoint(ROOT / "runs/expert/best.pt")[0]
    print("params", sum(p.numel() for p in net.parameters()))
    print("v1 h2h", S1["head_to_head"])


if __name__ == "__main__":
    import os
    os.chdir(ROOT)
    nets = {n: load_checkpoint(ROOT / f"runs/{n}/best.pt", DEV)[0] for n in ("novice", "expert")}
    learning(); test_suite(); selection(); maps(nets); internals(nets); numbers()
    print("ok")
