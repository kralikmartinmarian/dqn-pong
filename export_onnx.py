"""Export natrénovaných sietí do ONNX.

Model má statický batch = 1 + OBS_DIM (9): riadok 0 je skutočný stav, ďalšie riadky sú
stav s malou perturbáciou jednej vstupnej črty -> z rozdielov sa počíta "saliency"
(citlivosť siete na každý vstup) bez potreby gradientov. Statický tvar zároveň
umožňuje beh na Intel NPU (OpenVINO), ktoré dynamické tvary nepodporuje.

    python export_onnx.py            # exportuje runs/*/best.pt -> models/*.onnx
"""
from pathlib import Path

import torch

from dqn_pong.env import OBS_DIM
from dqn_pong.model import load_checkpoint, ExportWrapper

BATCH = 1 + OBS_DIM
OUT_NAMES = ["q_values", "hidden1", "hidden2", "value", "advantage"]


def export(ckpt: Path, out: Path):
    net, ck = load_checkpoint(ckpt)
    x = torch.zeros(BATCH, OBS_DIM)
    torch.onnx.export(ExportWrapper(net), (x,), str(out), input_names=["obs"],
                      output_names=OUT_NAMES, opset_version=18, dynamo=True, external_data=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(out)))
    # kontrola zhody ONNX vs PyTorch
    import onnxruntime as ort
    xr = torch.randn(BATCH, OBS_DIM) * 0.3 + 0.5
    ref = net(xr).detach().numpy()
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, {"obs": xr.numpy()})[0]
    err = abs(ref - got).max()
    # váhy zvlášť (pre kreslenie spojení v GUI)
    import numpy as np
    sd = {k: v.numpy() for k, v in net.state_dict().items()}
    np.savez(out.with_suffix(".weights.npz"), **sd)
    print(f"{ckpt} -> {out}  (krok {ck['step']:,}, max odchýlka ONNX/PyTorch {err:.2e})")


if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    for name in ("novice", "expert"):
        p = Path("runs") / name / "best.pt"
        if p.exists():
            export(p, Path("models") / f"{name}.onnx")
        else:
            print(f"chýba {p}")
