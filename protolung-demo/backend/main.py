"""Lung segmentation demo — FastAPI backend.
Serves the TorchScript EfficientNet-B0 U-Net + the built React frontend.
Pick a sample case or upload a chest X-ray → get the three stages back: the input,
the detected lungs overlaid in green, and the lungs cut out on their own.

Run:  cd backend && python3 main.py
"""
from __future__ import annotations
import os, glob, base64, uuid, tempfile
from collections import OrderedDict

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import model as M
import preprocess as P

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, "bundle")
SAMPLES_DIR = os.path.join(BUNDLE, "samples")
# Path to the TorchScript model — copy model.ts here from lung_demo.zip
WEIGHTS = os.path.join(BUNDLE, "model.ts")

# The frontend is ./frontend/dist in the dev tree and ./frontend_build in the
# packaged demo. Serve whichever is actually present rather than assuming one.
FRONTEND_CANDIDATES = [
    os.path.join(HERE, "..", "frontend_build"),
    os.path.join(HERE, "..", "frontend", "dist"),
]

MAX_UPLOADS = 20          # keep the newest N uploads; this is a demo, not a store
MAX_UPLOAD_BYTES = 32 * 1024 * 1024

os.makedirs(BUNDLE, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

app = FastAPI(title="ProtoLung — Lung Segmentation Demo", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CASES: "OrderedDict[str, dict]" = OrderedDict()

LUNG_GREEN = (0.15, 0.85, 0.15)
GT_BLUE = (0.15, 0.65, 0.95)


def _gray_rgb(a: np.ndarray) -> np.ndarray:
    g = np.clip(a, 0, 1)
    return (np.stack([g, g, g], -1) * 255).astype(np.uint8)


def _overlay_rgb(base: np.ndarray, mask: np.ndarray, color=LUNG_GREEN) -> np.ndarray:
    """Stage 2: the detected region tinted over the X-ray."""
    g = np.clip(base, 0, 1)
    rgb = np.stack([g, g, g], -1)
    m = mask > 0
    rgb[m] = 0.5 * rgb[m] + 0.5 * np.array(color)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def _cutout_rgba(base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Stage 3: the lungs alone — everything outside the mask goes transparent."""
    rgb = _gray_rgb(base)
    alpha = (mask > 0).astype(np.uint8) * 255
    return np.dstack([rgb, alpha])


def _to_dataurl(img: np.ndarray) -> str:
    """RGB or RGBA ndarray → PNG data-URL (alpha preserved)."""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA) if img.shape[-1] == 4 \
        else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    d = p.sum() + g.sum()
    return 1.0 if d == 0 else 2.0 * (p & g).sum() / d


def _load_samples():
    for f in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.npz"))):
        try:
            z = np.load(f, allow_pickle=True)
            cid = os.path.splitext(os.path.basename(f))[0]
            img = z["img"].astype(np.float32)       # (3, H, W)
            gt = z["gt"].astype(np.uint8) if "gt" in z.files else None
            name = "Case " + cid.split("_")[-1] if cid.startswith("case_") else cid
            CASES[cid] = dict(name=name, img=img, gt=gt, source="bundled")
        except Exception as e:
            print(f"[warn] failed to load {f}: {e}")


@app.on_event("startup")
def _startup():
    print(f"🫁 loading model from {WEIGHTS} ...")
    print("   ", M.load_model(WEIGHTS))
    _load_samples()
    print(f"✅ ready — model={M.is_ready()} | samples={len(CASES)}")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": M.info(), "n_samples": len(CASES)}


@app.get("/api/cases")
def list_cases():
    return [
        dict(id=cid, name=c["name"], source=c["source"], has_gt=c["gt"] is not None)
        for cid, c in CASES.items()
    ]


class SegReq(BaseModel):
    case_id: str


@app.post("/api/segment")
def segment(req: SegReq):
    c = CASES.get(req.case_id)
    if c is None:
        raise HTTPException(404, "unknown case_id")

    img = c["img"]           # (3, H, W) float32
    base = img[0]            # grayscale channel for display

    resp = {
        "case_id": req.case_id,
        "name": c["name"],
        "input": _to_dataurl(_gray_rgb(base)),
        "overlay": None,
        "cutout": None,
        "gt": None,
        "has_gt": c["gt"] is not None,
        "dice": None,
        "inference_ms": None,
        "coverage": None,
    }

    pred = None
    if M.is_ready():
        pred, ms = M.predict(img)
        resp["overlay"] = _to_dataurl(_overlay_rgb(base, pred))
        resp["cutout"] = _to_dataurl(_cutout_rgba(base, pred))
        resp["inference_ms"] = ms
        resp["coverage"] = round(float(pred.mean()) * 100, 1)

    if c["gt"] is not None:
        resp["gt"] = _to_dataurl(_overlay_rgb(base, c["gt"], color=GT_BLUE))
        if pred is not None:
            resp["dice"] = round(_dice(pred, c["gt"]), 4)

    return resp


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"file too large (max {MAX_UPLOAD_BYTES // 1024 // 1024} MB)")

    suffix = os.path.splitext(file.filename or "")[1].lower() or ".png"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(raw)
        tmp.close()
        img3ch = P.preprocess_xray(tmp.name)       # (3, 512, 512) float32
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"could not process this file: {e}")
    finally:
        if os.path.exists(tmp.name):
            os.unlink(tmp.name)

    cid = "upload_" + uuid.uuid4().hex[:8]
    name = os.path.basename(file.filename or "Upload")
    CASES[cid] = dict(name=name[:40], img=img3ch, gt=None, source="upload")

    # Evict the oldest uploads so a long demo session cannot grow without bound.
    uploads = [k for k, v in CASES.items() if v["source"] == "upload"]
    for old in uploads[:-MAX_UPLOADS]:
        CASES.pop(old, None)

    return {"case_id": cid, "has_gt": False}


# ---- serve the built React frontend ----
FRONTEND_DIST = next((p for p in FRONTEND_CANDIDATES if os.path.isdir(p)), None)

if FRONTEND_DIST:
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/")
    def _no_frontend():
        return {"message": "Frontend not built. Use the API at /api/* or see /docs"}


if __name__ == "__main__":
    import uvicorn
    if not FRONTEND_DIST:
        print("[warn] no frontend found in:", ", ".join(FRONTEND_CANDIDATES))
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
