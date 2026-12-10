"""Inferencia ONNX modelov na rôznych zariadeniach.

Backendy:
    cuda      – ONNX Runtime + CUDAExecutionProvider (NVIDIA GPU)
    tensorrt  – ONNX Runtime + TensorRT (ak je nainštalovaný)
    npu       – OpenVINO na Intel NPU (AI Boost)
    ov-gpu    – OpenVINO na integrovanej Intel GPU
    cpu       – ONNX Runtime CPU
    auto      – skúsi cuda -> npu -> cpu
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .env import OBS_DIM

BATCH = 1 + OBS_DIM
SAL_EPS = 0.05


def _add_cuda_dll_dirs():
    """Na Windows sprístupní CUDA/cuDNN DLL (z pip balíkov nvidia-* alebo z torch)."""
    if sys.platform != "win32":
        return
    try:
        import onnxruntime as ort
        ort.preload_dlls()
    except Exception:
        pass
    try:
        import torch  # noqa: F401 – načíta CUDA knižnice do procesu
        os.add_dll_directory(str(Path(torch.__file__).parent / "lib"))
    except Exception:
        pass


class OnnxPolicy:
    def __init__(self, path: str | Path, backend: str = "auto"):
        self.path = str(path)
        self.name = Path(path).stem
        order = ["cuda", "npu", "cpu"] if backend == "auto" else [backend]
        err = None
        for b in order:
            try:
                self._init(b)
                self.backend = b
                break
            except Exception as e:  # skúsi ďalší backend
                err = e
        else:
            raise RuntimeError(f"Žiadny backend nefunguje pre {path}: {err}")

    def _init(self, b):
        if b in ("cuda", "tensorrt", "cpu"):
            import onnxruntime as ort
            if b != "cpu":
                _add_cuda_dll_dirs()
            prov = {"cuda": ["CUDAExecutionProvider"],
                    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
                    "cpu": []}[b] + ["CPUExecutionProvider"]
            so = ort.SessionOptions()
            so.log_severity_level = 3
            s = ort.InferenceSession(self.path, so, providers=prov)
            if b != "cpu" and s.get_providers()[0] != prov[0]:
                raise RuntimeError(f"{prov[0]} sa nenačítal (chýbajú knižnice?)")
            self.device_desc = f"ONNX Runtime / {s.get_providers()[0]}"
            self._run = lambda x: s.run(None, {"obs": x})
        else:
            import openvino as ov
            core = ov.Core()
            dev = {"npu": "NPU", "ov-gpu": "GPU", "ov-cpu": "CPU"}[b]
            if dev not in core.available_devices and not any(d.startswith(dev) for d in core.available_devices):
                raise RuntimeError(f"OpenVINO zariadenie {dev} nie je dostupné")
            cm = core.compile_model(self.path, dev)
            req = cm.create_infer_request()
            self.device_desc = f"OpenVINO / {core.get_property(dev, 'FULL_DEVICE_NAME')}"
            outs = cm.outputs
            def run(x):
                r = req.infer({0: x})
                return [r[o] for o in outs]
            self._run = run

    def __call__(self, obs: np.ndarray) -> dict:
        """obs: (OBS_DIM,) -> dict s Q-hodnotami, aktiváciami a saliency."""
        x = np.repeat(obs[None].astype(np.float32), BATCH, 0)
        x[np.arange(1, BATCH), np.arange(OBS_DIM)] += SAL_EPS
        q, h1, h2, v, a = self._run(x)
        act = int(np.argmax(q[0]))
        sal = (q[1:, act] - q[0, act]) / SAL_EPS
        return {"q": q[0], "action": act, "h1": h1[0], "h2": h2[0], "value": float(v[0, 0]),
                "adv": a[0], "saliency": sal}
