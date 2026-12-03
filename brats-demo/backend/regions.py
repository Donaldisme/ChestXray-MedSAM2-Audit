"""BraTS region merge + Dice + colored overlays.

Mirrors the audited scoring module in MedSAM2_DoRA_self_v3.ipynb (cell s3_scoring):
disjoint labels {0,1,2,3} (3 == enhancing / BraTS label 4) → nested regions
    WT = {1,2,3}   TC = {1,3}   ET = {3}   (ET ⊆ TC ⊆ WT by construction)
"""
from __future__ import annotations
import numpy as np

# region → RGB colour (matches the notebook's data-preview overlay)
REGION_COLORS = {
    "WT": (38, 204, 38),    # green  (whole tumour: edema+core+enhancing)
    "TC": (255, 166, 0),    # orange (tumour core: core+enhancing)
    "ET": (230, 26, 26),    # red    (enhancing tumour)
}


def to_regions(disjoint: np.ndarray) -> dict[str, np.ndarray]:
    d = np.asarray(disjoint)
    return {"WT": np.isin(d, [1, 2, 3]), "TC": np.isin(d, [1, 3]), "ET": (d == 3)}


def dice_bin(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.asarray(pred).astype(bool); gt = np.asarray(gt).astype(bool)
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return 1.0                    # both empty → perfect (BraTS convention for absent ET)
    return float(2.0 * np.logical_and(pred, gt).sum() / denom)


def score_regions(pred_disjoint: np.ndarray, gt_disjoint: np.ndarray) -> dict[str, float]:
    pr, gr = to_regions(pred_disjoint), to_regions(gt_disjoint)
    return {r: dice_bin(pr[r], gr[r]) for r in ("WT", "TC", "ET")}


def region_coverage(disjoint: np.ndarray) -> dict[str, float]:
    reg = to_regions(disjoint); tot = disjoint.size
    return {r: round(100.0 * reg[r].sum() / tot, 3) for r in ("WT", "TC", "ET")}


def norm_gray(a: np.ndarray) -> np.ndarray:
    """1–99 percentile normalise a (possibly z-scored) modality slice → uint8 [0,255]."""
    a = np.asarray(a, dtype=np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def overlay_rgb(base_gray: np.ndarray, disjoint: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Colour the tumour regions over a grayscale base. Returns (H,W,3) uint8.

    Painted as nested regions so the enhancing core shows on top: WT then TC then ET.
    """
    g = (norm_gray(base_gray) * 255).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1).astype(np.float32)
    reg = to_regions(disjoint)
    for name in ("WT", "TC", "ET"):
        m = reg[name]
        if m.any():
            color = np.array(REGION_COLORS[name], dtype=np.float32)
            rgb[m] = (1 - alpha) * rgb[m] + alpha * color
    return np.clip(rgb, 0, 255).astype(np.uint8)


def gray_rgb(base_gray: np.ndarray) -> np.ndarray:
    g = (norm_gray(base_gray) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)
