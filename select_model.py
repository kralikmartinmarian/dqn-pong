"""Výber modelu cez ligu (round-robin turnaj vlastných checkpointov).

Skóre checkpointu = 0.5 * validácia proti skriptovaným súperom
                  + 0.5 * priemerná úspešnosť v turnaji proti ostatným checkpointom tej istej siete.
Druhá sieť (napr. novic pri výbere experta) sa NIKDY nepoužíva – žiadny únik informácie.

    python select_model.py --agent expert
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from dqn_pong.model import load_checkpoint
from dqn_pong.evaluate import head_to_head


def select(agent: str, max_ckpts: int = 14, min_step_frac: float = 0.25, device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path("runs") / agent
    cks = sorted((run / "checkpoints").glob("step_*.pt"))
    nets, meta = [], []
    for p in cks:
        net, ck = load_checkpoint(p, dev)
        meta.append({"path": str(p), "step": ck["step"], "val": ck["metrics"]["mean_winrate"]})
        nets.append(net)
    last = meta[-1]["step"]
    cand = [i for i, m in enumerate(meta) if m["step"] >= min_step_frac * last]
    # predvýber: najlepšie podľa validácie + posledné
    cand = sorted(set(sorted(cand, key=lambda i: -meta[i]["val"])[: max_ckpts - 3] + cand[-3:]))
    n = len(cand)
    M = np.full((n, n), np.nan)
    for a, b in itertools.combinations(range(n), 2):
        r1 = head_to_head(nets[cand[a]], nets[cand[b]], dev, n_envs=32, steps=1500, seed=a * 100 + b)
        r2 = head_to_head(nets[cand[b]], nets[cand[a]], dev, n_envs=32, steps=1500, seed=b * 100 + a)
        wa = (r1["a_winrate"] * r1["points"] + (1 - r2["a_winrate"]) * r2["points"]) / max(r1["points"] + r2["points"], 1)
        M[a, b], M[b, a] = wa, 1 - wa
    league = np.nanmean(M, 1)
    score = [0.5 * meta[c]["val"] + 0.5 * league[k] for k, c in enumerate(cand)]
    best = cand[int(np.argmax(score))]
    table = [{"step": meta[c]["step"], "val": meta[c]["val"], "league": float(league[k]), "score": float(score[k])}
             for k, c in enumerate(cand)]
    for row in table:
        mark = " <- vybraný" if row["step"] == meta[best]["step"] else ""
        print(f"[{agent}] krok {row['step']:>9,}  val {row['val']:.3f}  liga {row['league']:.3f}  skóre {row['score']:.3f}{mark}")
    shutil.copy(meta[best]["path"], run / "best.pt")
    (run / "selection.json").write_text(json.dumps({"selected_step": meta[best]["step"], "candidates": table,
                                                    "matrix": M.tolist()}, indent=2))
    return meta[best]["step"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    select(ap.parse_args().agent)
