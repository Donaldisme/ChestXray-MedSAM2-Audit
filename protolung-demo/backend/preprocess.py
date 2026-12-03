"""Preprocessing for chest X-ray lung segmentation.
CLAHE + letterbox → model.ts format (512×512, 3ch RGB, float32 [0,1]).

IMG_SIZE must stay at 512: the model is trained at 512 and degrades badly at 256
(mean Dice 0.99 → 0.73 on the bundled samples, worst case 0.24), so an upload
preprocessed at 256 would segment far worse than a bundled sample."""

from __future__ import annotations
import os
import numpy as np
import cv2

IMG_SIZE = 512


def _read_dicom(path: str) -> np.ndarray:
    """DICOM → uint8 grayscale. pydicom is optional; only needed for .dcm files."""
    try:
        import pydicom
    except ImportError:
        raise ValueError(
            "DICOM support needs pydicom — install it with:  pip3 install pydicom"
        )
    ds = pydicom.dcmread(path)
    a = ds.pixel_array.astype(np.float32)

    # Apply rescale slope/intercept when present, then window to the actual range.
    a = a * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        a = a.max() - a  # MONOCHROME1 stores inverted intensities

    lo, hi = np.percentile(a, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        raise ValueError("DICOM has no intensity range (blank image?)")
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def _read_grayscale(img_path: str) -> np.ndarray:
    if os.path.splitext(img_path)[1].lower() in (".dcm", ".dicom"):
        return _read_dicom(img_path)
    g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(
            "cannot read image — expected PNG, JPG, or DICOM (.dcm)"
        )
    return g


def preprocess_gray(g: np.ndarray) -> np.ndarray:
    """uint8 grayscale X-ray → (3, 512, 512) float32.

    Kept separate from file reading so the iOS parity test (coreml/clahe_parity.py) can
    exercise this exact code rather than a reimplementation of it."""
    if g.ndim != 2 or min(g.shape) < 16:
        raise ValueError(f"unexpected image shape {g.shape} — need a 2D X-ray")

    # CLAHE — local contrast, so ribs/soft tissue separate the way training data did.
    # Applied at native resolution, before the letterbox: that is the order the notebook
    # trained with, and it decides what statistics each tile sees.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)

    # Letterbox to IMG_SIZE, preserving aspect ratio. INTER_LINEAR unconditionally —
    # INTER_AREA would resample better when downscaling, but the notebook trained with
    # INTER_LINEAR at every scale and matching training beats resampling nicely.
    h, w = g.shape
    s = IMG_SIZE / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ph, pw = (IMG_SIZE - nh) // 2, (IMG_SIZE - nw) // 2
    g = cv2.copyMakeBorder(g, ph, IMG_SIZE - nh - ph, pw, IMG_SIZE - nw - pw,
                           cv2.BORDER_CONSTANT, 0)

    # Grayscale → RGB
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))  # (3, 512, 512)


def preprocess_xray(img_path: str) -> np.ndarray:
    """Load a chest X-ray, apply CLAHE + letterbox → (3, 512, 512) float32."""
    return preprocess_gray(_read_grayscale(img_path))
