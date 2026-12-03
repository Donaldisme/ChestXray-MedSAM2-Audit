"""Input preprocessing for the BraTS demo — mirrors MedSAM2_DoRA_self_v3.ipynb (cell s3_data).

Per-modality z-score (non-zero voxels) + letterbox to 512×512, channels = FLAIR, T1ce, T2.
Handles both bundled sample cases (already preprocessed .npz) and user-uploaded NIfTI volumes.
"""
from __future__ import annotations
import numpy as np

IMG_SIZE = 512
MODALITIES = ("flair", "t1ce", "t2")     # 3 channels, same order as training


def zscore(vol: np.ndarray) -> np.ndarray:
    m = vol > 0
    if m.sum() < 10:
        return vol.astype(np.float32)
    mu, sd = vol[m].mean(), vol[m].std() + 1e-6
    out = (vol - mu) / sd
    out[~m] = 0.0
    return out.astype(np.float32)


def remap_seg(seg: np.ndarray) -> np.ndarray:
    """BraTS labels {0,1,2,4} → disjoint class indices {0,1,2,3} (4→3)."""
    out = np.zeros_like(seg, dtype=np.int64)
    out[seg == 1] = 1; out[seg == 2] = 2; out[seg == 4] = 3
    return out


def letterbox(arr: np.ndarray, nearest: bool) -> np.ndarray:
    import cv2
    h, w = arr.shape[:2]
    s = IMG_SIZE / max(h, w)
    nh, nw = int(round(h * s)), int(round(w * s))
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    r = cv2.resize(arr, (nw, nh), interpolation=interp)
    ph, pw = (IMG_SIZE - nh) // 2, (IMG_SIZE - nw) // 2
    return cv2.copyMakeBorder(r, ph, IMG_SIZE - nh - ph, pw, IMG_SIZE - nw - pw,
                              cv2.BORDER_CONSTANT, value=0)


def load_nifti_case(paths: dict[str, str], seg_path: str | None = None):
    """paths: {'flair':.., 't1ce':.., 't2':..} → (chans[H,W,D,3] float32, seg[H,W,D]|None)."""
    import nibabel as nib
    mods = [zscore(nib.load(paths[m]).get_fdata().astype(np.float32)) for m in MODALITIES]
    chans = np.stack(mods, axis=-1)
    seg = None
    if seg_path:
        seg = remap_seg(nib.load(seg_path).get_fdata().astype(np.int64))
    return chans, seg


def volume_to_slices(chans: np.ndarray, seg: np.ndarray | None, cap: int | None = 40):
    """Axial slices → (imgs[N,3,512,512] float32, segs[N,512,512] int64|None).

    With a mask, keep tumour-bearing slices; otherwise keep the informative middle band.
    """
    D = chans.shape[2]
    if seg is not None:
        idxs = [d for d in range(D) if (seg[:, :, d] > 0).sum() > 20]
        if not idxs:
            idxs = list(range(D // 3, 2 * D // 3))
    else:
        idxs = list(range(int(D * 0.30), int(D * 0.72)))       # skip empty top/bottom slices
        idxs = [d for d in idxs if chans[:, :, d, 0].std() > 1e-3] or list(range(D // 3, 2 * D // 3))
    if cap and len(idxs) > cap:
        step = len(idxs) / cap
        idxs = [idxs[int(i * step)] for i in range(cap)]

    imgs, segs = [], []
    for d in idxs:
        imgs.append(np.transpose(letterbox(chans[:, :, d, :], nearest=False), (2, 0, 1)).astype(np.float32))
        if seg is not None:
            segs.append(letterbox(seg[:, :, d].astype(np.uint8), nearest=True).astype(np.int64))
    imgs = np.stack(imgs)
    segs = np.stack(segs) if seg is not None else None
    return imgs, segs
