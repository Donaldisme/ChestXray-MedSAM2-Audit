"""Compact-specialist loader + inference — the small model that runs locally.

Architecture == the deployable arm in MedSAM2_DoRA_self_v3.ipynb (cell s3_models):
    smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None, in_channels=3, classes=4)
No MedSAM2, no prompt — a standalone ~4M-param / ~15-20 MB PyTorch model, CPU-friendly.

Drop the Colab-trained weights at bundle/specialist.pt (state_dict) and this loads them.
Until then, make_placeholder.py writes a random-init model so the whole UI is demoable.
"""
from __future__ import annotations
import os
import numpy as np

N_CLASSES = 4
_MODEL = None
_INFO = {"loaded": False, "path": None, "params": 0, "trained": False, "device": "cpu"}


def build_specialist(n_cls: int = N_CLASSES):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None,
                    in_channels=3, classes=n_cls)


def load_model(weights_path: str):
    """Load the specialist state_dict. Returns info dict; never raises (records error instead)."""
    global _MODEL, _INFO
    import torch
    try:
        net = build_specialist(N_CLASSES)
        trained = False
        if weights_path and os.path.exists(weights_path):
            sd = torch.load(weights_path, map_location="cpu")
            sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
            net.load_state_dict(sd, strict=False)
            trained = True
        net.eval()
        _MODEL = net
        _INFO = {"loaded": True, "path": weights_path, "trained": trained,
                 "params": int(sum(p.numel() for p in net.parameters())),
                 "size_mb": round(sum(p.numel() * 4 for p in net.parameters()) / 1e6, 1),
                 "device": "cpu", "error": None}
    except Exception as e:  # noqa: BLE001
        _MODEL = None
        _INFO = {"loaded": False, "path": weights_path, "trained": False,
                 "params": 0, "device": "cpu", "error": str(e)[:200]}
    return _INFO


def info() -> dict:
    return dict(_INFO)


def is_ready() -> bool:
    return _MODEL is not None


def predict_slice(img_3ch: np.ndarray) -> np.ndarray:
    """img_3ch: (3,512,512) float32 (already z-scored/letterboxed). Returns disjoint (512,512) uint8 {0..3}."""
    import torch
    if _MODEL is None:
        raise RuntimeError("model not loaded")
    x = torch.from_numpy(np.asarray(img_3ch, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        logits = _MODEL(x)                       # (1,4,512,512)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
