#!/usr/bin/env python3
"""
ProtoLung Server — Ollama-style local API for chest X-ray lung segmentation.

Start the server:
    python protolung_server.py serve

Then call it:
    curl -X POST http://localhost:11434/segment \
      -F "image=@chest_xray.png" \
      -o mask.png

    curl http://localhost:11434/health

Or use the CLI client:
    python protolung_server.py segment chest_xray.png
    python protolung_server.py segment chest_xray.png --overlay
"""

import os
import sys
import io
import base64
import json
import argparse
import traceback
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get("PROTOLUNG_WEIGHTS", os.path.join(SCRIPT_DIR, "weights"))
MEDSAM2_DIR = os.environ.get("MEDSAM2_PATH", os.path.join(SCRIPT_DIR, "MedSAM2"))

if MEDSAM2_DIR not in sys.path:
    sys.path.insert(0, MEDSAM2_DIR)

import numpy as np
import cv2
import torch
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════
# PFA Module
# ═══════════════════════════════════════════════════════════════
class PrototypicalFeatureAlignment(torch.nn.Module):
    def __init__(self, feat_dim, n_prototypes=8, temperature=0.1):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.temperature = temperature
        self.prototypes = torch.nn.Parameter(torch.randn(n_prototypes, feat_dim))
        self.proj = torch.nn.Sequential(
            torch.nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
            torch.nn.BatchNorm2d(feat_dim),
            torch.nn.GELU(),
            torch.nn.Conv2d(feat_dim, feat_dim, 1, bias=False),
        )

    def forward(self, feat_map):
        B, C, H, W = feat_map.shape
        proj = self.proj(feat_map)
        proj_flat = proj.reshape(B, C, -1).permute(0, 2, 1)
        proj_norm = F.normalize(proj_flat, dim=-1)
        proto_norm = F.normalize(self.prototypes, dim=-1)
        sim = torch.matmul(proj_norm, proto_norm.t()) / self.temperature
        return sim.permute(0, 2, 1).reshape(B, self.n_prototypes, H, W), proj.detach()


# ═══════════════════════════════════════════════════════════════
# Model loader (singleton)
# ═══════════════════════════════════════════════════════════════
_model_cache = {}


def load_model(device="cpu"):
    if device in _model_cache:
        return _model_cache[device]

    from hydra.core.global_hydra import GlobalHydra
    from hydra import initialize_config_dir
    from sam2.build_sam import build_sam2
    from peft import PeftModel
    import gc
    from collections import OrderedDict

    for _ in range(3):
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        gc.collect()
    os.environ["HYDRA_FULL_ERROR"] = "1"

    config_dir = os.path.join(MEDSAM2_DIR, "sam2", "configs")
    checkpoint = os.path.join(MEDSAM2_DIR, "checkpoints", "MedSAM2_latest.pt")

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        sam2 = build_sam2("sam2.1_hiera_t512.yaml", checkpoint)

    sam2 = PeftModel.from_pretrained(sam2, WEIGHTS_DIR)
    sam2 = sam2.merge_and_unload()
    sam2.to(device)
    sam2.eval()

    # PFA
    pfa = None
    pfa_path = os.path.join(WEIGHTS_DIR, "pfa_state.pt")
    if os.path.exists(pfa_path):
        pfa_state = torch.load(pfa_path, map_location=device, weights_only=True)
        proto_weight = pfa_state.get("prototypes")
        proj_state = OrderedDict()
        for k, v in pfa_state.items():
            if k.startswith("proj."):
                proj_state[k[5:]] = v
        if proto_weight is not None:
            n_proto, feat_dim = proto_weight.shape
            pfa = PrototypicalFeatureAlignment(feat_dim=feat_dim, n_prototypes=n_proto, temperature=0.1).to(device)
            pfa.prototypes.data = proto_weight
            if proj_state:
                pfa.proj.load_state_dict(proj_state)
            pfa.eval()

    sam_base = sam2.base_model.model if hasattr(sam2, "base_model") else sam2
    img_size = int(getattr(sam_base, "image_size", 512))

    _model_cache[device] = (sam2, pfa, img_size, device)
    return _model_cache[device]


# ═══════════════════════════════════════════════════════════════
# Preprocessing
# ═══════════════════════════════════════════════════════════════
def preprocess(image_bytes, img_size=512):
    """CLAHE + letterbox."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot decode image")

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    h, w = img.shape
    scale = img_size / max(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = (img_size - new_h) // 2
    pad_w = (img_size - new_w) // 2
    padded = cv2.copyMakeBorder(resized, pad_h, img_size - new_h - pad_h,
                                pad_w, img_size - new_w - pad_w,
                                cv2.BORDER_CONSTANT, value=0)

    rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0), (h, w), (pad_h, pad_w, scale), img


# ═══════════════════════════════════════════════════════════════
# Bounding box
# ═══════════════════════════════════════════════════════════════
def auto_lung_box(img_gray):
    _, thresh = cv2.threshold(img_gray, 30, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) >= 2:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
        x1, y1, w1, h1 = cv2.boundingRect(contours[0])
        x2, y2, w2, h2 = cv2.boundingRect(contours[1])
        return np.array([min(x1, x2) - 20, min(y1, y2) - 20,
                         max(x1 + w1, x2 + w2) + 30, max(y1 + h1, y2 + h2) + 30])
    h, w = img_gray.shape
    return np.array([int(0.05 * w), int(0.08 * h), int(0.95 * w), int(0.92 * h)])


# ═══════════════════════════════════════════════════════════════
# Feature extraction
# ═══════════════════════════════════════════════════════════════
def extract_sam2_features(model, imgs, img_size):
    sam_base = model.base_model.model if hasattr(model, "base_model") else model
    backbone_out = sam_base.forward_image(imgs)
    _, vision_feats, _, _ = sam_base._prepare_backbone_features(backbone_out)
    if getattr(sam_base, "directly_add_no_mem_embed", False):
        vision_feats[-1] = vision_feats[-1] + sam_base.no_mem_embed
    B = imgs.shape[0]
    sizes = [(img_size // 4, img_size // 4), (img_size // 8, img_size // 8), (img_size // 16, img_size // 16)]
    feats = [feat.permute(1, 2, 0).view(B, -1, *sz) for feat, sz in zip(vision_feats[::-1], sizes[::-1])][::-1]
    return feats[-1], feats[:-1]


# ═══════════════════════════════════════════════════════════════
# Core segmentation
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def segment(model, pfa, img_tensor, box, img_size, device):
    img_tensor = img_tensor.to(device)
    box_tensor = torch.from_numpy(np.asarray(box, dtype=np.float32)).to(device)
    sam_base = model.base_model.model if hasattr(model, "base_model") else model
    spe = sam_base.sam_prompt_encoder
    smd = sam_base.sam_mask_decoder

    image_embed, high_res_features = extract_sam2_features(model, img_tensor, img_size)
    sparse, dense = spe(points=None, boxes=box_tensor.unsqueeze(0).unsqueeze(0), masks=None)
    low_res, _, _, _ = smd(
        image_embeddings=image_embed, image_pe=spe.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=False, repeat_image=False, high_res_features=high_res_features,
    )
    mask = F.interpolate(low_res, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mask_prob = torch.sigmoid(mask).squeeze().cpu().numpy()
    return (mask_prob > 0.5).astype(np.uint8) * 255


def postprocess(mask, orig_size, pad_info):
    pad_h, pad_w, scale = pad_info
    h_p, w_p = mask.shape
    cropped = mask[pad_h:h_p - pad_h, pad_w:w_p - pad_w]
    return cv2.resize(cropped, (orig_size[1], orig_size[0]), interpolation=cv2.INTER_NEAREST)


# ═══════════════════════════════════════════════════════════════
# Full pipeline
# ═══════════════════════════════════════════════════════════════
def run_segmentation(image_bytes, device="cpu"):
    model, pfa, img_size, dev = load_model(device)
    tensor, orig_size, pad_info, raw_img = preprocess(image_bytes, img_size)
    box = auto_lung_box(raw_img)
    mask = segment(model, pfa, tensor, box, img_size, dev)
    mask_final = postprocess(mask, orig_size, pad_info)
    return mask_final


# ═══════════════════════════════════════════════════════════════
# FastAPI Server (Ollama-style)
# ═══════════════════════════════════════════════════════════════
def serve(host="0.0.0.0", port=11434, device="cpu"):
    try:
        from fastapi import FastAPI, UploadFile, File, Query
        from fastapi.responses import Response, JSONResponse
        import uvicorn
    except ImportError:
        print("❌ fastapi & uvicorn required. Install: pip install fastapi uvicorn python-multipart")
        sys.exit(1)

    app = FastAPI(title="ProtoLung", version="1.0.0", docs_url="/")

    @app.on_event("startup")
    def startup():
        print(f"🫁 Loading ProtoLung model on {device}...")
        load_model(device)
        print("✅ Model ready!")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": "ProtoLung", "device": device}

    @app.post("/segment")
    async def segment_endpoint(
        image: UploadFile = File(...),
        format: str = Query("png", enum=["png", "json", "both"]),
    ):
        try:
            image_bytes = await image.read()
            mask = run_segmentation(image_bytes, device)

            # PNG response
            _, png_bytes = cv2.imencode(".png", mask)
            png_b64 = base64.b64encode(png_bytes).decode()

            if format == "png":
                return Response(content=png_bytes.tobytes(), media_type="image/png")
            elif format == "json":
                fg_pixels = int((mask > 0).sum())
                total = int(mask.size)
                return JSONResponse({
                    "mask_base64": png_b64,
                    "foreground_pixels": fg_pixels,
                    "total_pixels": total,
                    "coverage_pct": round(100 * fg_pixels / total, 2),
                })
            else:  # both
                return Response(content=png_bytes.tobytes(), media_type="image/png",
                                headers={"X-Foreground-Pixels": str(int((mask > 0).sum()))})
        except Exception as e:
            traceback.print_exc()
            return JSONResponse({"error": str(e)}, status_code=500)

    print(f"\n🫁 ProtoLung Server starting on http://{host}:{port}")
    print(f"   Docs: http://localhost:{port}/")
    print(f"   Health: curl http://localhost:{port}/health")
    print(f"   Segment: curl -X POST http://localhost:{port}/segment -F 'image=@xray.png' -o mask.png")
    print()
    uvicorn.run(app, host=host, port=port, log_level="warning")


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════
def cli_segment(args):
    with open(args.input, "rb") as f:
        image_bytes = f.read()

    print(f"🫁 Segmenting {args.input}...")
    mask = run_segmentation(image_bytes, args.device)

    output = args.output or args.input.rsplit(".", 1)[0] + "_mask.png"
    cv2.imwrite(output, mask)
    fg = (mask > 0).sum()
    print(f"✅ Saved → {output}  |  Foreground: {fg:,} px  |  Coverage: {100*fg/mask.size:.1f}%")

    if args.overlay:
        orig = cv2.imread(args.input)
        if orig is not None:
            if mask.shape[:2] != orig.shape[:2]:
                mask_r = cv2.resize(mask, (orig.shape[1], orig.shape[0]))
            else:
                mask_r = mask
            colored = np.zeros_like(orig)
            colored[:] = (0, 255, 0)
            masked = cv2.bitwise_and(colored, colored, mask=mask_r)
            overlay = cv2.addWeighted(orig, 1.0, masked, 0.4, 0)
            ov_path = output.rsplit(".", 1)[0] + "_overlay.png"
            cv2.imwrite(ov_path, overlay)
            print(f"✅ Overlay → {ov_path}")


def main():
    parser = argparse.ArgumentParser(description="ProtoLung — Chest X-ray Lung Segmentation Agent")
    sub = parser.add_subparsers(dest="command")

    # serve
    p_serve = sub.add_parser("serve", help="Start local API server (like Ollama)")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=11434)
    p_serve.add_argument("--device", default="cpu")

    # segment
    p_seg = sub.add_parser("segment", help="Segment a single image")
    p_seg.add_argument("input", help="Path to chest X-ray image")
    p_seg.add_argument("--output", "-o", default=None)
    p_seg.add_argument("--overlay", action="store_true")
    p_seg.add_argument("--device", default="cpu")

    args = parser.parse_args()

    if args.command == "serve":
        serve(args.host, args.port, args.device)
    elif args.command == "segment":
        cli_segment(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
