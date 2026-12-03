ProtoLung — Chest X-ray Lung Segmentation Demo
===============================================

WHAT'S INSIDE:
  backend/         — FastAPI server (model.ts + API)
  ProtoLung.command — Double-click to launch (Mac)
  lung_proteus_export.ipynb — Colab training notebook
  frontend_build/  — Pre-built React frontend

HOW TO RUN:
  1. Double-click ProtoLung.command
  2. Browser opens → http://localhost:8000
  3. Click any sample case, or drop in your own chest X-ray

  The launcher runs the copy of the app next to it, so this folder can be moved
  or handed to someone else as-is. It waits for the model to finish loading
  before opening the browser. Ctrl+C (or closing the window) stops the server.

WHAT YOU SEE:
  Each case is shown as three stages —
    1. Input     — the chest X-ray as the model receives it
    2. Detected  — the predicted lung field, tinted green
    3. Extracted — the lungs alone, background removed
  Tick "Ground truth" to overlay the reference mask in blue and eyeball it
  against the prediction. The reveal animation is presentation only; the
  "Inference" tile reports the real measured time for that run.

REQUIREMENTS 
  python3 with: torch, opencv-python, fastapi, uvicorn, numpy
  Optional: pydicom  (only needed to upload .dcm files — pip3 install pydicom)

PERFORMANCE:
  The server picks the fastest device at startup, no configuration needed:
    Apple Silicon (MPS, fp16) ~13 ms per image
    CPU (fp32)               ~216 ms per image
  MPS fp16 was verified to produce masks identical to CPU fp32 on the bundled
  samples (same Dice, 100% pixel agreement), so the speedup costs no accuracy.

IMPORTANT — INPUT SIZE:
  The model is trained at 512x512. preprocess.py IMG_SIZE must stay 512.
  At 256 it degrades badly: mean Dice 0.99 -> 0.73 on the bundled samples,
  with the worst case collapsing to 0.24. If uploads ever look far worse than
  the bundled cases, check IMG_SIZE first.

TO RETRAIN:
  1. Upload lung_proteus_export.ipynb to Colab (A100)
  2. Run all cells
  3. Download lung_demo.zip
  4. Replace backend/bundle/model.ts with new model.ts

TO REBUILD THE FRONTEND:
  The React source lives in ~/money/lung_demo/frontend (not in this folder).
    cd ~/money/lung_demo/frontend && npm run build
    rm -rf <this folder>/frontend_build
    cp -R dist <this folder>/frontend_build
  `npm run build` typechecks first, so type errors cannot reach a build.

MODEL SPECS:
  Architecture: EfficientNet-B0 U-Net (KD from MedSAM2+DoRA+PPM teacher)
  Size: 25.8 MB (FP32) / 13.3 MB (FP16)
  Params: 6.25M
  Input: 512x512, 3-channel, float32 [0,1], CLAHE + letterboxed
  Test Dice: 0.983 (student)
  Teacher: MedSAM2 155.8 MB → Student 25.8 MB = 6.0x smaller

  NOTE — the "15.7 MB student / 9.9x compression" figure in the older README does
  not match the model.ts actually shipped here, which is 25.8 MB (6.25M params x
  4 bytes, FP32). Against the 155.8 MB teacher that is 6.0x, not 9.9x. 9.9x only
  holds for a 15.7 MB artifact; ~11.7x would hold for the 13.3 MB FP16 export.
  The UI derives this ratio from the real file size, so whatever you ship is what
  it claims. Worth settling before quoting a number to anyone.
