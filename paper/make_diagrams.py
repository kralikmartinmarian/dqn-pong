"""Schematic figures for the paper (architecture, agent-environment loop, training pipeline).

    python paper/make_diagrams.py   ->  paper/figures/*.png
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dqn_pong.env import FEATURE_NAMES, fold_y, PongConfig  # noqa: E402

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
BLUE = "#1a8fd0"; DARK = "#1d1f24"; GREY = "#b9bec7"; LBLUE = "#d6ecf8"
ORANGE = "#e8833a"; PBLUE = "#3a7fe8"; FIELD = "#141821"
plt.rcParams.update({"font.family": "Arial", "font.size": 11})

# ------------------------------------------------------------------ helpers
STATE = dict(bx=0.42, by=0.58, vx=-0.021, vy=-0.012, ly=0.35, ry=0.62, h=0.18)


def pong_frame(ax, x0, y0, w, h, state=STATE, traj=True, lw=1.0):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=FIELD, ec="#4a5266", lw=lw * 1.5, zorder=2))
    for yy in np.arange(y0 + 0.02 * h, y0 + h, 0.07 * h):
        ax.plot([x0 + w / 2] * 2, [yy, yy + 0.035 * h], c="#3a4256", lw=lw, zorder=3)
    c = PongConfig()
    for px, py, col in ((c.paddle_margin, state["ly"], PBLUE), (1 - c.paddle_margin, state["ry"], ORANGE)):
        ax.add_patch(FancyBboxPatch((x0 + (px - 0.008) * w, y0 + (1 - py - state["h"] / 2) * h), 0.016 * w,
                                    state["h"] * h, boxstyle="round,pad=0,rounding_size=0.004", fc=col, ec="none", zorder=4))
    if traj:
        face = c.paddle_margin + c.paddle_w / 2
        ts = np.linspace(0, (face - state["bx"]) / state["vx"], 16)
        ys = fold_y(state["by"] + state["vy"] * ts, c.ball_r)
        ax.scatter(x0 + (state["bx"] + state["vx"] * ts) * w, y0 + (1 - ys) * h, s=2.5 * lw, c="#6c7590", zorder=3)
    ax.add_patch(Circle((x0 + state["bx"] * w, y0 + (1 - state["by"]) * h), 0.014 * min(w, h * 1.3), fc="white", zorder=5))


def relu_badge(ax, x, y, r=0.32):
    ax.add_patch(Circle((x, y), r, fc=BLUE, ec="none", zorder=6))
    ax.plot([x - 0.55 * r, x - 0.05 * r, x + 0.5 * r], [y - 0.2 * r, y - 0.2 * r, y + 0.35 * r],
            c="white", lw=2.6, solid_capstyle="round", zorder=7)


def button(ax, x, y, w, h, text, fc=BLUE, tc="white", ec=None, fs=12, bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec or fc, lw=1.2, zorder=6))
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else "normal", zorder=7)


def arrow(ax, p, q, col="#555", lw=2.2, style="-|>", ms=18, rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def header(ax, x, y, text):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=15)
    ax.plot([x], [y - 0.12], marker="v", ms=9, c=DARK)


def dot_column(ax, x, ys, n_fade=4, active=None, s=26):
    n = len(ys)
    for i, y in enumerate(ys):
        fade = min(i, n - 1 - i)
        col = DARK if fade >= n_fade else ["#d9dce1", "#c4c8cf", "#a3a8b1", "#80858f"][fade]
        ax.scatter([x], [y], s=s, c=col, zorder=4)
    if active is not None:
        ax.scatter([x], [ys[active]], s=s * 2.2, c=BLUE, zorder=5, ec="white", lw=1)


# ------------------------------------------------------------ fig 1: network
def fig_architecture():
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 17); ax.set_ylim(-0.3, 10.3); ax.axis("off")
    # environment frame
    pong_frame(ax, 0.1, 3.35, 2.2, 1.75, lw=1.0)
    ax.text(1.2, 2.95, "game state\n(one frame)", ha="center", va="top", fontsize=11, color="#555")
    # input features
    vals = [0.42, 0.58, -0.62, -0.35, 0.35, 0.62, 0.23, 0.90]
    ys_in = np.linspace(7.9, 0.9, 8)
    header(ax, 4.15, 8.55, "Input\n(8 features)")
    for y, n, v in zip(ys_in, FEATURE_NAMES, vals):
        ax.plot([2.3, 3.55], [4.22, y], c=BLUE, lw=0.8, alpha=0.55, zorder=1)
        ax.add_patch(Rectangle((3.55, y - 0.3), 1.2, 0.6, fc=LBLUE, ec=BLUE, lw=1.3, zorder=3))
        ax.text(4.15, y, f"{v:+.2f}", ha="center", va="center", fontsize=10.5, zorder=4)
        ax.text(4.9, y, n, ha="left", va="center", fontsize=10, color="#444")
    ax.text(4.15, 0.2, "egocentric, mirrored\nfor the right player", ha="center", va="top", fontsize=9.5, color="#777")
    # hidden layers
    ys_h = np.linspace(8.25, 0.35, 28)
    x1, x2 = 8.05, 10.35
    header(ax, x1, 8.55, "Fully connected\n128 units")
    header(ax, x2, 8.55, "Fully connected\n128 units")
    a1, a2 = 13, 15
    for y in ys_in[[0, 2, 3, 5, 7]]:
        ax.plot([4.75, x1], [y, ys_h[a1]], c=BLUE, lw=1.1, zorder=2)
    for y in ys_in[[1, 4, 6]]:
        ax.plot([4.75, x1], [y, ys_h[a1]], c=BLUE, lw=0.8, alpha=0.4, zorder=2)
    for j in (5, 8, 10, 13, 17, 20, 23):
        ax.plot([x1, x2], [ys_h[j], ys_h[a2]], c=BLUE, lw=1.0, zorder=2)
    relu_badge(ax, 6.65, 4.3, 0.42); ax.text(6.65, 3.62, "LayerNorm\n+ ReLU", ha="center", va="top", fontsize=9.5, color="#555", bbox=dict(fc="white", ec="none", pad=1), zorder=8)
    relu_badge(ax, 9.2, 4.3, 0.42); ax.text(9.2, 3.62, "LayerNorm\n+ ReLU", ha="center", va="top", fontsize=9.5, color="#555", bbox=dict(fc="white", ec="none", pad=1), zorder=8)
    dot_column(ax, x1, ys_h, active=a1)
    dot_column(ax, x2, ys_h, active=a2)
    ax.text(x1, -0.15, "h1", ha="center", fontsize=11, color="#555")
    ax.text(x2, -0.15, "h2", ha="center", fontsize=11, color="#555")
    # dueling heads
    xv = 12.35
    header(ax, xv + 0.15, 8.55, "Dueling\nheads")
    yV, yA = 6.4, [3.9, 3.0, 2.1]
    for j in (2, 6, 9, 12, 15, 19, 22, 25):
        ax.plot([x2, xv - 0.45], [ys_h[j], yV], c=BLUE, lw=0.8, alpha=0.6, zorder=2)
        for ya in yA:
            ax.plot([x2, xv - 0.45], [ys_h[j], ya], c=BLUE, lw=0.5, alpha=0.3, zorder=2)
    button(ax, xv, yV, 0.9, 0.7, "V(s)", fc="white", tc=BLUE, ec=BLUE, fs=13)
    ax.text(xv, yV + 0.55, "state value", ha="center", fontsize=9.5, color="#555")
    for ya, n in zip(yA, ["STAY", "UP", "DOWN"]):
        button(ax, xv, ya, 0.9, 0.62, f"A·{n[0]}", fc="white", tc=BLUE, ec=BLUE, fs=11)
    ax.text(xv, 1.45, "advantage A(s,a)", ha="center", fontsize=9.5, color="#555")
    # aggregation
    xq = 14.35
    header(ax, xq + 0.3, 8.55, "Q-values\n→ action")
    ax.text(xq + 0.1, 7.45, "Q = V + A − mean(A)", ha="center", fontsize=11.5,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f3f6f9", ec=GREY))
    yq = [5.4, 4.3, 3.2]
    for ya, q, lab, chosen in zip(yA, yq, ["■  STAY", "▲  UP", "▼  DOWN"], [False, True, False]):
        arrow(ax, (xv + 0.47, yV), (xq - 0.8, q), col=GREY, lw=1.0, ms=8)
        arrow(ax, (xv + 0.47, ya), (xq - 0.8, q), col=BLUE, lw=1.2, ms=8)
        button(ax, xq + 0.05, q, 1.6, 0.72, lab, fc=BLUE if chosen else "white", tc="white" if chosen else BLUE, ec=BLUE)
    ax.text(xq + 0.05, 2.35, "argmax → action\n(ε-greedy in training)", ha="center", va="top", fontsize=9.5, color="#555")
    # paddle "controller"
    px = 16.35
    arrow(ax, (xq + 0.9, yq[1]), (px - 0.4, yq[1]), col=DARK, lw=2, ms=16)
    ax.add_patch(FancyBboxPatch((px - 0.13, 3.5), 0.26, 1.6, boxstyle="round,pad=0,rounding_size=0.08", fc=PBLUE, ec="none"))
    ax.annotate("", xy=(px, 5.75), xytext=(px, 5.2), arrowprops=dict(arrowstyle="-|>", color=PBLUE, lw=2.5, mutation_scale=18))
    ax.text(px, 3.15, "paddle", ha="center", va="top", fontsize=10.5, color="#555")
    ax.text(8.5, 10.25, "Dueling Double-DQN used in this study  (8 → 128 → 128 → V, A → Q;  ≈19 k parameters, exported to ONNX)",
            ha="center", va="top", fontsize=13, color="#333")
    fig.savefig(OUT / "architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------- fig 2: agent / environment
def mini_net(ax, cx, cy, scale=1.0):
    rng = np.random.default_rng(3)
    cols = [8, 10, 10, 3]
    xs = [cx - 1.5 * scale + i * scale for i in range(4)]
    pts = []
    for x, n in zip(xs, cols):
        ys = np.linspace(cy + 1.25 * scale, cy - 1.25 * scale, n) if n > 3 else np.array([cy + 0.6, cy, cy - 0.6]) * 1
        pts.append([(x, y) for y in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                if rng.random() < 0.35:
                    ax.plot([p[0], q[0]], [p[1], q[1]], c=BLUE, lw=0.6, alpha=0.5, zorder=2)
    palette = [BLUE, ORANGE, "#58b368", "#c74b7a", "#7a5cc7", "#e0b030"]
    for i, layer in enumerate(pts):
        for p in layer:
            r = 0.09 + 0.07 * rng.random()
            ax.add_patch(Circle(p, r * scale, fc=palette[rng.integers(len(palette))] if 0 < i < 3 else DARK, ec=DARK, lw=0.8, zorder=3))


def fig_loop():
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.text(2.3, 6.5, "Agent", ha="center", fontsize=34)
    ax.text(2.3, 6.0, "Dueling Double-DQN", ha="center", fontsize=13, color="#555")
    ax.add_patch(FancyBboxPatch((0.4, 1.7), 3.8, 3.9, boxstyle="round,pad=0.05,rounding_size=0.35", fc="#f6f8fb", ec=GREY, lw=1.5))
    mini_net(ax, 2.3, 3.65, 1.0)
    ax.text(2.3, 1.25, "GPU (CUDA) in training\nONNX on GPU / NPU / CPU in play", ha="center", va="top", fontsize=10.5, color="#555")
    ax.text(12.0, 6.5, "Environment", ha="center", fontsize=34)
    pong_frame(ax, 9.3, 1.2, 5.4, 4.9, lw=2.0)
    ax.text(12.0, 0.85, "opponent: scripted bot  or  frozen snapshot of itself (self-play)", ha="center", va="top", fontsize=10.5, color="#555")
    # (1) observation
    y1, y2, y3 = 5.35, 3.6, 1.95
    arrow(ax, (8.9, y1), (4.6, y1), col="#444", lw=2.4, ms=24)
    ax.text(5.0, y1 + 0.17, r"(1) Observation  $s_t$", fontsize=16, fontweight="bold", color="#555", va="bottom")
    vec = ["ball x", "ball y", "vx", "vy", "own y", "opp y", "Δy", "h"]
    for i, v in enumerate(vec):
        ax.add_patch(Rectangle((7.0 + i * 0.235, y1 - 0.62), 0.22, 0.42, fc=LBLUE, ec=BLUE, lw=1))
    ax.text(6.85, y1 - 0.41, "8-D feature\nvector", ha="right", va="center", fontsize=9.5, color="#555")
    # (2) action
    arrow(ax, (4.6, y2), (8.9, y2), col="#444", lw=2.4, ms=24)
    ax.text(5.0, y2 + 0.17, r"(2) Action  $a_t$", fontsize=16, fontweight="bold", color="#555", va="bottom")
    for i, lab in enumerate(["■", "▲", "▼"]):
        button(ax, 7.35 + i * 0.55, y2 + 0.48, 0.45, 0.42, lab, fs=11)
    ax.text(8.05, y2 - 0.42, "STAY / UP / DOWN", ha="center", fontsize=9.5, color="#555")
    # (3) reward
    arrow(ax, (8.9, y3), (4.6, y3), col="#444", lw=2.4, ms=24)
    ax.text(5.0, y3 + 0.17, r"(3) Reward  $r_t$", fontsize=16, fontweight="bold", color="#555", va="bottom")
    ax.text(7.2, y3 - 0.5, "+1 goal   −1 conceded   +0.1 hit", ha="center", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.3", fc=DARK, ec="none"), color="white", family="Consolas")
    fig.savefig(OUT / "agent_environment.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ------------------------------------------------------- fig 3: training loop
def box(ax, x, y, w, h, title, body="", fc="white", ec=BLUE, tc=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.6, zorder=3))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color=tc, zorder=4)
    if body:
        ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=10, color="#444", zorder=4, linespacing=1.45)


def fig_training():
    fig, ax = plt.subplots(figsize=(16, 8.4))
    ax.set_xlim(0, 16); ax.set_ylim(0, 8.4); ax.axis("off")
    # environments
    for k in range(4):
        pong_frame(ax, 0.3 + k * 0.12, 5.2 - k * 0.12, 2.3, 1.75, traj=False, lw=0.7)
    ax.text(1.62, 7.25, "32 parallel games", ha="center", fontsize=12.5, fontweight="bold")
    ax.text(1.62, 4.55, "domain randomisation:\npaddle ±15 %, ball ±15 %\nnew opponent every rally", ha="center", va="top", fontsize=9.5, color="#555")
    box(ax, 0.3, 0.75, 2.85, 1.95, "Opponent pool", "scripted bots\n(speed, noise, prediction)\n+ frozen snapshots\n(self-play, expert only)", fc="#fff6ef", ec=ORANGE)
    arrow(ax, (1.7, 2.75), (1.7, 3.6), col=ORANGE, lw=1.8)
    # replay buffer
    box(ax, 4.0, 5.0, 2.9, 2.3, "Replay buffer", "600 k transitions\nstored in GPU memory\n(s, a, r, s′, done)\n+ input noise σ=0.01", fc=LBLUE)
    arrow(ax, (3.05, 6.1), (3.95, 6.1), col=DARK)
    ax.text(3.5, 6.3, "store", ha="center", fontsize=9.5, color="#555")
    # online / target
    box(ax, 7.8, 5.0, 2.8, 2.3, "Online network Q", "Dueling MLP\nAdamW, lr 3e-4 → cosine\nweight decay 1e-4")
    box(ax, 7.8, 2.3, 2.8, 1.6, r"Target network $Q^{-}$", "slow copy\nsoft update τ = 0.005", fc="#f3f6f9", ec=GREY)
    arrow(ax, (6.95, 6.1), (7.75, 6.1), col=DARK)
    ax.text(7.35, 6.3, "batch 512", ha="center", fontsize=9.5, color="#555")
    arrow(ax, (9.2, 4.95), (9.2, 3.95), col=GREY, style="-|>", lw=1.8)
    ax.text(9.05, 4.45, r"$\theta^{-} \leftarrow \tau\theta + (1-\tau)\theta^{-}$", fontsize=9.5, color="#555", va="center", ha="right")
    # action path back to env
    arrow(ax, (9.2, 7.35), (2.0, 7.55), col=BLUE, lw=1.8, rad=0.12)
    ax.text(5.7, 8.05, "ε-greedy action  (ε: 1.0 → 0.02)", ha="center", fontsize=10.5, color=BLUE)
    # loss
    box(ax, 11.5, 3.35, 4.2, 2.6, "Double-DQN target & loss", "", fc="white", ec=DARK)
    ax.text(13.6, 5.2, r"$a^{*} = \arg\max_a Q(s', a)$", ha="center", fontsize=11, family="Cambria")
    ax.text(13.6, 4.62, r"$y = r + \gamma\,(1-\mathrm{done})\,Q^{-}(s', a^{*})$", ha="center", fontsize=11, family="Cambria")
    ax.text(13.6, 4.02, r"$L = \mathrm{Huber}(Q(s,a) - y)$", ha="center", fontsize=11, family="Cambria")
    ax.text(13.6, 3.55, "γ = 0.99,  grad-clip 10", ha="center", fontsize=9.5, color="#555")
    arrow(ax, (10.65, 6.1), (11.45, 5.3), col=DARK)
    arrow(ax, (10.65, 2.75), (11.45, 3.8), col=GREY)
    arrow(ax, (11.45, 4.6), (10.65, 5.6), col="#c74b4b", rad=0.25)
    ax.text(10.75, 4.55, r"$\nabla L$", fontsize=11, color="#c74b4b")
    # model selection
    box(ax, 11.5, 0.6, 4.2, 2.0, "Evaluation & selection", "held-out validation suite (OOD physics)\nearly stopping (patience)\nleague round-robin of checkpoints\n→ best.pt → ONNX", fc="#f1f9f2", ec="#58b368")
    arrow(ax, (13.6, 3.3), (13.6, 2.65), col="#58b368", lw=1.8)
    ax.text(13.75, 2.97, "checkpoint every 100 k steps", ha="left", va="center", fontsize=9.5, color="#3d8a4b")
    fig.savefig(OUT / "training_pipeline.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture(); fig_loop(); fig_training()
    print("ok ->", OUT)
