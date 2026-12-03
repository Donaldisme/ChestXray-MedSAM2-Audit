"""Create a PLACEHOLDER bundle so the demo runs before the real model is trained.

Writes:
  bundle/cases/synthetic_XX.npz   — a few fake "brain" cases (noise + concentric-ring tumour + GT)
  bundle/specialist.pt            — a random-init specialist (if torch+smp available)

The whole UI/pipeline is then exercisable end-to-end. When you download the Colab-trained
model, just overwrite bundle/specialist.pt (and drop real cases into bundle/cases/) — no code
changes. Real cases are produced by the notebook's export cell (see README).
"""
from __future__ import annotations
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "bundle", "cases")
WEIGHTS = os.path.join(HERE, "bundle", "specialist.pt")
IMG = 512


def _synthetic_case(seed: int, n_slices: int = 14):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n_slices, 3, IMG, IMG), np.float32)
    segs = np.zeros((n_slices, IMG, IMG), np.uint8)
    yy, xx = np.ogrid[:IMG, :IMG]
    cy, cx = rng.integers(180, 332), rng.integers(180, 332)
    for k in range(n_slices):
        # tumour grows then shrinks across slices (so the slider shows change)
        scale = 1.0 - abs(k - n_slices / 2) / (n_slices / 2) * 0.7
        r = int((60 + rng.integers(-6, 6)) * max(scale, 0.15))
        base = rng.normal(0, 1, (IMG, IMG)).astype(np.float32)
        # a faint "skull/brain" disc so it looks vaguely anatomical
        brain = ((yy - IMG // 2) ** 2 + (xx - IMG // 2) ** 2) <= (210) ** 2
        base[brain] += 1.2
        wt = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        tc = (yy - cy) ** 2 + (xx - cx) ** 2 <= (r * 0.6) ** 2
        et = (yy - cy) ** 2 + (xx - cx) ** 2 <= (r * 0.3) ** 2
        segs[k][wt] = 2; segs[k][tc] = 1; segs[k][et] = 3
        for c in range(3):
            ch = base.copy()
            ch[wt] += 2.0 + c * 0.8              # tumour brighter, modality-dependent
            imgs[k, c] = ch
    return imgs.astype(np.float16), segs


def main():
    os.makedirs(CASES, exist_ok=True)
    for i in range(3):
        imgs, segs = _synthetic_case(seed=100 + i)
        np.savez_compressed(os.path.join(CASES, f"synthetic_{i:02d}.npz"),
                            imgs=imgs, segs=segs, name=f"Synthetic demo #{i+1}")
    print(f"✅ wrote 3 synthetic cases → {CASES}")

    try:
        import torch
        import segmentation_models_pytorch as smp
        net = smp.Unet(encoder_name="efficientnet-b0", encoder_weights=None, in_channels=3, classes=4)
        torch.save(net.state_dict(), WEIGHTS)
        n = sum(p.numel() for p in net.parameters())
        print(f"✅ wrote RANDOM-INIT placeholder model → {WEIGHTS} ({n/1e6:.1f}M params)")
        print("   (predictions will be garbage until you overwrite it with the trained .pt)")
    except Exception as e:  # noqa: BLE001
        print(f"ℹ️ skipped placeholder model (torch/smp not installed here): {str(e)[:120]}")
        print("   The app still runs and shows ground-truth overlays; add bundle/specialist.pt for predictions.")


if __name__ == "__main__":
    main()
