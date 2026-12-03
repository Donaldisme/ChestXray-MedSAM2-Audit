# BraTS ProtoSeg — local demo app

A **React + FastAPI** demo for the `self_v3` project: brain-tumour segmentation (WT / TC / ET)
with the **compact specialist** (EfficientNet-B0 + U-Net, ~15–20 MB) running **locally** — no
MedSAM2, no GPU required. Pick a bundled case or upload a scan, scrub through axial slices, and
see the predicted regions vs ground truth with per-region Dice.

```
brats_demo/
  backend/    FastAPI + the specialist model (reuses self_v3 preprocessing & scoring)
    bundle/   ← drop the trained model + sample cases here (specialist.pt, cases/*.npz)
  frontend/   Vite + React + TypeScript + Tailwind
```

## Quick start

```bash
# 1) backend deps
cd brats_demo/backend
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt

# 2) get a bundle to serve
#    (a) BEFORE the model is trained — placeholder so the UI works end-to-end:
python make_placeholder.py
#    (b) AFTER training — unzip the notebook's export into bundle/ (overwrites the placeholder):
#        unzip self_v3_demo_bundle.zip -d bundle/

# 3) build the frontend (served by the backend at /)
cd ../frontend
npm install
npm run build

# 4) run
cd ../backend
python main.py            # → http://localhost:8000
```

Dev mode (hot reload): run `uvicorn main:app --reload --port 8000` in `backend/` and, in another
terminal, `npm run dev` in `frontend/` (opens :5173, proxies `/api` to the backend).

## Where the trained model plugs in

The notebook `MedSAM2_DoRA_self_v3.ipynb` has an **export cell** (`s3_export_bundle`) that, after
training, writes `self_v3_demo_bundle.zip` containing:

- `specialist.pt` — the best compact specialist (full-budget) = the deployable model
- `cases/<id>.npz` — a few preprocessed test cases (`imgs`, `segs`, `name`) for the demo dropdown

Download it from Colab, then `unzip … -d backend/bundle/`. **No code changes** — the backend
picks up `bundle/specialist.pt` and `bundle/cases/*.npz` on startup. The header badge shows
`trained` (green) once the real weights are loaded, `placeholder` (purple) otherwise.

## API (for reference)

| Method | Path | Purpose |
|---|---|---|
| GET  | `/api/health` | model + case status |
| GET  | `/api/cases` | list bundled/uploaded cases |
| POST | `/api/segment` | `{case_id, slice_idx, modality}` → input/pred/gt PNGs + Dice |
| POST | `/api/upload` | 3 NIfTI modalities (FLAIR/T1ce/T2) → temporary case |

Notes: the specialist is a standalone `smp.Unet`; inference is a single CPU forward per slice.
Preprocessing (per-modality z-score + 512² letterbox) and the WT/TC/ET merge mirror the notebook
exactly, so the app's numbers match the study.
