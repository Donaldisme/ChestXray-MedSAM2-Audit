"""Lung segmentation demo — TorchScript model loader.
Loads model.ts (EfficientNet-B0 U-Net TorchScript) — only needs torch, no smp/peft.

Picks the fastest device available at load time: Apple MPS in fp16 when present,
otherwise CPU in fp32. On the bundled samples MPS fp16 returns masks identical to
CPU fp32 (same Dice, 100% pixel agreement) at ~17x the speed, so this is not a
quality-for-speed tradeoff."""

from __future__ import annotations
import os
import time
import numpy as np

IMG_SIZE = 512  # must match preprocess.IMG_SIZE — the model is trained at 512

_MODEL = None
_READY = False
_DEVICE = "cpu"
_DTYPE = None
_INFO: dict = {"loaded": False}


def _pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def _sync():
    import torch
    if _DEVICE == "mps":
        torch.mps.synchronize()


def load_model(weights_path: str) -> str:
    global _MODEL, _READY, _DEVICE, _DTYPE, _INFO
    import torch
    try:
        if not os.path.exists(weights_path):
            _READY = False
            _INFO = {"loaded": False, "error": f"weights not found at {weights_path}"}
            return f"weights not found at {weights_path}"

        _DEVICE, _DTYPE = _pick_device()
        m = torch.jit.load(weights_path, map_location=_DEVICE)
        if _DTYPE == torch.float16:
            m = m.half()
        m.eval()
        _MODEL = m
        _READY = True

        params = sum(p.numel() for p in m.parameters())
        _INFO = {
            "loaded": True,
            "params": params,
            "size_mb": round(os.path.getsize(weights_path) / 1e6, 1),
            "device": _DEVICE,
            "precision": "fp16" if _DTYPE == torch.float16 else "fp32",
            "arch": "EfficientNet-B0 U-Net",
            "input_size": IMG_SIZE,
        }
        _warmup()
        return (f"loaded {params:,} params on {_DEVICE} ({_INFO['precision']}) "
                f"· warmup {_INFO.get('warmup_ms')} ms")
    except Exception as e:
        _READY = False
        _INFO = {"loaded": False, "error": str(e)}
        return f"error: {e}"


def _warmup():
    """The first MPS inference pays a shader-compile cost. Spend it at startup so
    the first click of a demo is as fast as every later one."""
    import torch
    if _MODEL is None:
        return
    x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=_DEVICE, dtype=_DTYPE)
    t = time.perf_counter()
    with torch.no_grad():
        _MODEL(x)
    _sync()
    _INFO["warmup_ms"] = round((time.perf_counter() - t) * 1000, 1)


def is_ready() -> bool:
    return _READY


def info() -> dict:
    return dict(_INFO)


def predict(img: np.ndarray) -> tuple[np.ndarray, float]:
    """img: (3, H, W) float32 [0,1] → (mask (H, W) bool, inference_ms)"""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(img[None])).to(_DEVICE, _DTYPE)
    t = time.perf_counter()
    with torch.no_grad():
        logit = _MODEL(x)
        mask = torch.sigmoid(logit)[0, 0].float() > 0.5
    _sync()
    ms = round((time.perf_counter() - t) * 1000, 1)
    return mask.cpu().numpy(), ms
