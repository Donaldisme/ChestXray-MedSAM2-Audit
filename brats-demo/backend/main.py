"""BraTS brain-tumour segmentation demo — FastAPI backend.

Serves the compact-specialist model (local, small) over a small JSON API and hosts the
built React frontend. Segmentation overlays are returned as base64 PNG data-URLs so the
frontend can render them directly. Sample cases live in bundle/cases/*.npz; user uploads
(3 NIfTI modalities) become temporary in-memory cases.

Run:  uvicorn main:app --port 8000   (from the backend/ directory)
"""
from __future__ import annotations
import os, io, glob, base64, uuid, tempfile

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # cwd-independent local imports
import model as M
import preprocess as P
import regions as R

HERE = os.path.dirname(os.path.abspath(__file__))
BUNDLE = os.path.join(HERE, "bundle")
CASES_DIR = os.path.join(BUNDLE, "cases")
WEIGHTS = os.path.join(BUNDLE, "specialist.pt")
FRONTEND_DIST = os.path.join(HERE, "..", "frontend", "dist")

app = FastAPI(title="BraTS ProtoSeg Demo", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CASES: dict[str, dict] = {}          # case_id -> {name, imgs(N,3,H,W) f32, segs(N,H,W)|None, has_gt, source}


def _to_dataurl(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _register_case(cid: str, name: str, imgs: np.ndarray, segs, source: str):
    CASES[cid] = dict(name=name, imgs=np.asarray(imgs, np.float32),
                      segs=(None if segs is None else np.asarray(segs)),
                      has_gt=segs is not None, source=source)


def _load_bundled_cases():
    for f in sorted(glob.glob(os.path.join(CASES_DIR, "*.npz"))):
        try:
            z = np.load(f, allow_pickle=True)
            cid = os.path.splitext(os.path.basename(f))[0]
            name = str(z["name"]) if "name" in z else cid
            segs = z["segs"] if "segs" in z.files else None
            _register_case(cid, name, z["imgs"], segs, source="bundled")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed to load case {f}: {e}")


@app.on_event("startup")
def _startup():
    os.makedirs(CASES_DIR, exist_ok=True)
    print(f"🧠 loading model from {WEIGHTS} ...")
    print("   ", M.load_model(WEIGHTS))
    _load_bundled_cases()
    print(f"✅ ready — model_loaded={M.is_ready()} | cases={len(CASES)}")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": M.info(), "n_cases": len(CASES)}


@app.get("/api/cases")
def list_cases():
    out = []
    for cid, c in CASES.items():
        out.append(dict(id=cid, name=c["name"], n_slices=int(c["imgs"].shape[0]),
                        has_gt=c["has_gt"], source=c["source"]))
    return sorted(out, key=lambda x: (x["source"] != "bundled", x["name"]))


class SegReq(BaseModel):
    case_id: str
    slice_idx: int
    modality: str = "flair"      # flair | t1ce | t2


@app.post("/api/segment")
def segment(req: SegReq):
    c = CASES.get(req.case_id)
    if c is None:
        raise HTTPException(404, "unknown case_id")
    n = c["imgs"].shape[0]
    i = max(0, min(req.slice_idx, n - 1))
    ch = {"flair": 0, "t1ce": 1, "t2": 2}.get(req.modality, 0)
    base = c["imgs"][i, ch]

    resp = {"slice_idx": i, "n_slices": n, "input": _to_dataurl(R.gray_rgb(base)),
            "has_gt": c["has_gt"], "dice": None, "coverage": None,
            "gt": None, "pred": None, "model_trained": M.info().get("trained", False)}

    if M.is_ready():
        pred = M.predict_slice(c["imgs"][i])
        resp["pred"] = _to_dataurl(R.overlay_rgb(base, pred))
        resp["coverage"] = R.region_coverage(pred)
        if c["has_gt"]:
            gt = c["segs"][i]
            resp["gt"] = _to_dataurl(R.overlay_rgb(base, gt))
            resp["dice"] = {k: round(v, 4) for k, v in R.score_regions(pred, gt).items()}
    elif c["has_gt"]:
        resp["gt"] = _to_dataurl(R.overlay_rgb(base, c["segs"][i]))
    return resp


@app.post("/api/upload")
async def upload(flair: UploadFile = File(...), t1ce: UploadFile = File(...), t2: UploadFile = File(...)):
    tmp = tempfile.mkdtemp(prefix="brats_up_")
    paths = {}
    try:
        for tag, up in [("flair", flair), ("t1ce", t1ce), ("t2", t2)]:
            ext = ".nii.gz" if up.filename.endswith(".gz") else ".nii"
            p = os.path.join(tmp, f"{tag}{ext}")
            with open(p, "wb") as fh:
                fh.write(await up.read())
            paths[tag] = p
        chans, _ = P.load_nifti_case(paths, seg_path=None)
        imgs, _ = P.volume_to_slices(chans, None, cap=48)
        cid = "upload_" + uuid.uuid4().hex[:8]
        _register_case(cid, f"Uploaded ({imgs.shape[0]} slices)", imgs, None, source="upload")
        return {"case_id": cid, "n_slices": int(imgs.shape[0]), "has_gt": False}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not read NIfTI upload: {str(e)[:160]}")


# ---- serve the built React frontend (if present) ----
if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/")
    def _no_frontend():
        return {"message": "Frontend not built yet. Run `npm install && npm run build` in ../frontend, "
                           "or use the API at /api/*. Docs at /docs."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
