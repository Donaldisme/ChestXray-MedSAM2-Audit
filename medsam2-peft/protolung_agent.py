#!/usr/bin/env python3
"""
ProtoLung Inference Agent
==========================
One-command lung segmentation from chest X-ray using your trained ProtoLung model.

Usage:
    python protolung_agent.py <input_image> [--output OUTPUT] [--device cpu|cuda]

Examples:
    python protolung_agent.py chest_xray.png
    python protolung_agent.py chest_xray.png --output result.png
    python protolung_agent.py chest_xray.png --device cuda --show

Requirements:
    pip install torch torchvision opencv-python peft matplotlib
    + MedSAM2 cloned & installed from https://github.com/bowang-lab/MedSAM2

Model files expected in ./weights/ (or set PROTOLUNG_WEIGHTS env var):
    adapter_config.json   — PEFT adapter config
    adapter_model.safetensors — AdaLoRA weights
    pfa_state.pt          — PFA prototype weights
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F

# ── Paths ──────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.environ.get("PROTOLUNG_WEIGHTS", os.path.join(SCRIPT_DIR, "weights"))
MEDSAM2_DIR = os.environ.get("MEDSAM2_PATH", os.path.join(SCRIPT_DIR, "MedSAM2"))

# ── Ensure MedSAM2 is importable ───────────────────────────────
if MEDSAM2_DIR not in sys.path:
    sys.path.insert(0, MEDSAM2_DIR)


def load_protolung(device="cpu"):
    """Load MedSAM2 base + your trained ProtoLung adapter + PFA."""
    from hydra.core.global_hydra import GlobalHydra
    from hydra import initialize_config_dir
    from sam2.build_sam import build_sam2
    from peft import PeftModel

    # Clear Hydra to avoid re-init issues
    import gc
    for _ in range(3):
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        gc.collect()
    os.environ["HYDRA_FULL_ERROR"] = "1"

    # Load base MedSAM2
    config_dir = os.path.join(MEDSAM2_DIR, "sam2", "configs")
    checkpoint = os.path.join(MEDSAM2_DIR, "checkpoints", "MedSAM2_latest.pt")

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"MedSAM2 checkpoint not found at {checkpoint}.\n"
            f"Download it with: cd {MEDSAM2_DIR} && bash download.sh"
        )

    with initialize_config_dir(version_base=None, config_dir=config_dir):
        sam2 = build_sam2("sam2.1_hiera_t512.yaml", checkpoint)

    # Load your adapter
    adapter_path = os.path.join(WEIGHTS_DIR, "adapter_model")
    if not os.path.exists(os.path.join(WEIGHTS_DIR, "adapter_config.json")):
        raise FileNotFoundError(f"adapter_config.json not found in {WEIGHTS_DIR}")

    sam2 = PeftModel.from_pretrained(sam2, WEIGHTS_DIR)
    sam2 = sam2.merge_and_unload()  # Merge for faster inference
    sam2.to(device)
    sam2.eval()

    # Load PFA prototype head
    pfa_path = os.path.join(WEIGHTS_DIR, "pfa_state.pt")
    pfa = None
    if os.path.exists(pfa_path):
        from collections import OrderedDict
        pfa_state = torch.load(pfa_path, map_location=device, weights_only=True)

        # Reconstruct PFA from saved state
        proto_weight = pfa_state.get("prototypes")
        proj_state = OrderedDict()
        for k, v in pfa_state.items():
            if k.startswith("proj."):
                proj_state[k[5:]] = v

        if proto_weight is not None:
            n_prototypes, feat_dim = proto_weight.shape
            pfa = PrototypicalFeatureAlignment(
                feat_dim=feat_dim,
                n_prototypes=n_prototypes,
                temperature=0.1,
            ).to(device)
            pfa.prototypes.data = proto_weight
            if proj_state:
                pfa.proj.load_state_dict(proj_state)
            pfa.eval()

    # Derive IMG_SIZE from model
    sam_base = sam2.base_model.model if hasattr(sam2, "base_model") else sam2
    img_size = int(getattr(sam_base, "image_size", 512))

    return sam2, pfa, img_size, device


# ── PFA Module ──────────────────────────────────────────────────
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
        proto_logits = sim.permute(0, 2, 1).reshape(B, self.n_prototypes, H, W)
        return proto_logits, proj.detach()


# ── Preprocessing ───────────────────────────────────────────────
def preprocess(image_path, img_size=512):
    """CLAHE + letterbox → (1, 3, H, W) tensor."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    # Letterbox to IMG_SIZE × IMG_SIZE
    h, w = img.shape
    scale = img_size / max(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_h = (img_size - new_h) // 2
    pad_w = (img_size - new_w) // 2
    img_padded = cv2.copyMakeBorder(
        resized, pad_h, img_size - new_h - pad_h,
        pad_w, img_size - new_w - pad_w,
        cv2.BORDER_CONSTANT, value=0,
    )

    # To RGB tensor
    img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_GRAY2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0), (h, w), (pad_h, pad_w, scale)


# ── Auto Bounding Box ──────────────────────────────────────────
def auto_lung_box(img_gray):
    """Auto-detect lung bounding box via Otsu thresholding."""
    _, thresh = cv2.threshold(img_gray, 30, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) >= 2:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
        x1, y1, w1, h1 = cv2.boundingRect(contours[0])
        x2, y2, w2, h2 = cv2.boundingRect(contours[1])
        box = np.array([
            min(x1, x2) - 20, min(y1, y2) - 20,
            max(x1 + w1, x2 + w2) + 30, max(y1 + h1, y2 + h2) + 30
        ])
    else:
        h, w = img_gray.shape
        box = np.array([int(0.05 * w), int(0.08 * h), int(0.95 * w), int(0.92 * h)])
    return box


# ── SAM2 Feature Extraction ─────────────────────────────────────
def extract_sam2_features(model, imgs, img_size):
    sam_base = model.base_model.model if hasattr(model, "base_model") else model
    backbone_out = sam_base.forward_image(imgs)
    _, vision_feats, _, _ = sam_base._prepare_backbone_features(backbone_out)
    if getattr(sam_base, "directly_add_no_mem_embed", False):
        vision_feats[-1] = vision_feats[-1] + sam_base.no_mem_embed
    B = imgs.shape[0]
    bb_feat_sizes = [
        (img_size // 4, img_size // 4),
        (img_size // 8, img_size // 8),
        (img_size // 16, img_size // 16),
    ]
    feats = [
        feat.permute(1, 2, 0).view(B, -1, *sz)
        for feat, sz in zip(vision_feats[::-1], bb_feat_sizes[::-1])
    ][::-1]
    return feats[-1], feats[:-1]


# ── Inference ───────────────────────────────────────────────────
@torch.no_grad()
def segment(model, pfa, img_tensor, box, img_size, device):
    """Run ProtoLung inference on a single image."""
    img_tensor = img_tensor.to(device)
    box_tensor = torch.from_numpy(np.asarray(box, dtype=np.float32)).to(device)

    sam_base = model.base_model.model if hasattr(model, "base_model") else model
    spe = sam_base.sam_prompt_encoder
    smd = sam_base.sam_mask_decoder

    # Encode
    image_embed, high_res_features = extract_sam2_features(model, img_tensor, img_size)

    # Prompt
    sparse, dense = spe(
        points=None,
        boxes=box_tensor.unsqueeze(0).unsqueeze(0),
        masks=None,
    )

    # Decode
    low_res_masks, _, _, _ = smd(
        image_embeddings=image_embed,
        image_pe=spe.get_dense_pe(),
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        multimask_output=False,
        repeat_image=False,
        high_res_features=high_res_features,
    )

    # Upsample mask to IMG_SIZE
    mask = F.interpolate(
        low_res_masks, size=(img_size, img_size),
        mode="bilinear", align_corners=False,
    )
    mask_prob = torch.sigmoid(mask).squeeze().cpu().numpy()
    mask_binary = (mask_prob > 0.5).astype(np.uint8) * 255

    return mask_prob, mask_binary


def postprocess(mask_binary, orig_size, pad_info):
    """Remove letterbox padding & resize back to original dimensions."""
    pad_h, pad_w, scale = pad_info
    h_padded, w_padded = mask_binary.shape

    # Crop padding
    cropped = mask_binary[pad_h:h_padded - pad_h, pad_w:w_padded - pad_w]
    # Resize to original
    orig_h, orig_w = orig_size
    result = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return result


# ── Overlay Visualization ───────────────────────────────────────
def overlay_mask(image_path, mask, alpha=0.4, color=(0, 255, 0)):
    """Overlay segmentation mask on original image."""
    orig = cv2.imread(image_path)
    if orig is None:
        return mask  # fallback

    if len(mask.shape) == 2:
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    # Resize mask if needed
    if mask.shape[:2] != orig.shape[:2]:
        mask_rgb = cv2.resize(mask_rgb, (orig.shape[1], orig.shape[0]))

    # Color the mask
    colored = np.zeros_like(orig)
    colored[:, :] = color[::-1]  # BGR
    colored = cv2.bitwise_and(colored, colored, mask=mask)

    return cv2.addWeighted(orig, 1.0, colored, alpha, 0)


# ── Main ────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="ProtoLung — Chest X-ray Lung Segmentation Agent"
    )
    parser.add_argument("input", help="Path to chest X-ray image")
    parser.add_argument("--output", "-o", default=None,
                        help="Output path for segmentation mask (default: <input>_mask.png)")
    parser.add_argument("--overlay", "-v", default=None,
                        help="Output path for overlay visualization")
    parser.add_argument("--device", "-d", default="cpu",
                        help="Device: cpu or cuda (default: cpu)")
    parser.add_argument("--show", "-s", action="store_true",
                        help="Display result with matplotlib")
    parser.add_argument("--weights", "-w", default=None,
                        help="Path to weights directory")
    args = parser.parse_args()

    # Override weights dir
    weights_dir = args.weights or WEIGHTS_DIR
    os.environ["PROTOLUNG_WEIGHTS"] = weights_dir

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("⚠ CUDA not available, falling back to CPU")
        device = "cpu"

    print(f"🫁 ProtoLung Agent")
    print(f"   Device : {device}")
    print(f"   Weights: {weights_dir}")
    print(f"   Input  : {args.input}")

    # Load model
    print("📦 Loading model...")
    model, pfa, img_size, device = load_protolung(device)
    print(f"   IMG_SIZE = {img_size}")
    if pfa is not None:
        print(f"   PFA loaded ({pfa.n_prototypes} prototypes)")

    # Preprocess
    print("🔧 Preprocessing (CLAHE + letterbox)...")
    img_tensor, orig_size, pad_info = preprocess(args.input, img_size)

    # Auto-detect lung box
    img_gray = cv2.imread(args.input, cv2.IMREAD_GRAYSCALE)
    box = auto_lung_box(img_gray)
    print(f"   Auto lung box: {box}")

    # Segment
    print("🔬 Segmenting...")
    mask_prob, mask_binary = segment(model, pfa, img_tensor, box, img_size, device)

    # Postprocess
    mask_final = postprocess(mask_binary, orig_size, pad_info)
    print(f"   Mask shape: {mask_final.shape} | Foreground pixels: {(mask_final > 0).sum()}")

    # Save mask
    output_path = args.output or args.input.rsplit(".", 1)[0] + "_mask.png"
    cv2.imwrite(output_path, mask_final)
    print(f"✅ Mask saved → {output_path}")

    # Save overlay
    if args.overlay:
        overlay = overlay_mask(args.input, mask_final)
        cv2.imwrite(args.overlay, overlay)
        print(f"✅ Overlay saved → {args.overlay}")

    # Display
    if args.show:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(cv2.imread(args.input, cv2.IMREAD_GRAYSCALE), cmap="gray")
        axes[0].set_title("Input X-ray")
        axes[0].axis("off")
        axes[1].imshow(mask_final, cmap="gray")
        axes[1].set_title("Lung Mask")
        axes[1].axis("off")
        axes[2].imshow(cv2.cvtColor(overlay_mask(args.input, mask_final), cv2.COLOR_BGR2RGB))
        axes[2].set_title("Overlay")
        axes[2].axis("off")
        plt.tight_layout()
        plt.show()

    print("🏁 Done!")


if __name__ == "__main__":
    main()
