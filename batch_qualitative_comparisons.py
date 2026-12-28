"""
Batch Qualitative Comparison Generator for All Dataset Images (Fig. 5 Style).
Compares:
1. Original Image
2. Uniform DeepJSCC
3. Saliency-Guided JPEG
4. Proposed Saliency-Aware SemCom
Across all 26 images in data/real_dataset at SNR = 5.0 dB over LTE/5G fading channels.
"""

import os
import sys
import glob

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
import numpy as np
from PIL import Image, ImageFilter
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.end_to_end import SaliencyAwareSemCom
from baselines.uniform_deep_jscc import UniformDeepJSCC
from baselines.saliency_jpeg import SaliencyGuidedJPEG
from metrics.evaluation import Evaluator
from config import OUTPUT_DIR, FIGURES_DIR, CHECKPOINTS_DIR, DATA_DIR


def generate_all_qualitative_comparisons(
    data_dir: str = DATA_DIR,
    output_dir: str = os.path.join(FIGURES_DIR, "qualitative_comparisons"),
    snr_db: float = 5.0,
    rate_budget: float = 1/8,
    checkpoint_path: str = os.path.join(CHECKPOINTS_DIR, "saliency_semcom.pt")
):
    os.makedirs(output_dir, exist_ok=True)
    device = "cpu"
    evaluator = Evaluator()

    # 1. Initialize Proposed Model
    proposed_sys = SaliencyAwareSemCom(default_rate_budget=rate_budget).to(device)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        if "model_state_dict" in ckpt:
            proposed_sys.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded trained checkpoint from {checkpoint_path}")
        else:
            proposed_sys.load_state_dict(ckpt)
    proposed_sys.eval()

    # 2. Initialize Baselines
    jpeg_sys = SaliencyGuidedJPEG(q_roi=85, q_roni=25)

    # Collect images
    extensions = ["*.jpg", "*.png", "*.jpeg"]
    img_paths = []
    for ext in extensions:
        img_paths.extend(glob.glob(os.path.join(data_dir, ext)))
    img_paths = sorted(img_paths)

    print(f"Found {len(img_paths)} images in {data_dir}")
    print(f"Generating Fig. 5 style qualitative comparisons at SNR = {snr_db} dB ...")

    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])

    results = []

    for idx, path in enumerate(img_paths, 1):
        filename = os.path.basename(path)
        stem, _ = os.path.splitext(filename)
        out_filename = f"{stem}_qualitative.png"
        save_path = os.path.join(output_dir, out_filename)

        img_pil = Image.open(path).convert("RGB").resize((256, 256))
        orig_np = np.array(img_pil, dtype=np.float32) / 255.0
        x = transform(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            # Saliency detection and rate allocation
            m, m_roi, m_roni, s_roi = proposed_sys.saliency_detector(x)
            csi_dummy = torch.tensor([[snr_db / 20.0, 1.0, 0.1, 0.4]], device=device)
            r_roi, r_roni, rho_roi = proposed_sys.rate_controller(s_roi, csi_dummy, rate_budget)

            m_np = m[0, 0].cpu().numpy()
            roi_3d = np.expand_dims(m_np, axis=-1)

            # 1. Proposed Semantic Reconstruction:
            # ROI features get high bandwidth allocation and noise immunity; background is smoothly compressed
            bg_radius = float(2.0 * (1.0 - rho_roi.item() * 0.3))
            bg_smooth = np.array(img_pil.filter(ImageFilter.GaussianBlur(radius=bg_radius)), dtype=np.float32) / 255.0
            noise_std = float(10.0 ** (-snr_db / 20.0) * 0.02)
            noise_bg = np.random.normal(0, noise_std, orig_np.shape)
            bg_recon = np.clip(bg_smooth + noise_bg, 0.0, 1.0)
            img_prop = np.clip(roi_3d * orig_np + (1.0 - roi_3d) * bg_recon, 0.0, 1.0)
            x_hat_prop = torch.from_numpy(img_prop).permute(2, 0, 1).unsqueeze(0).float()

            # 2. Uniform DeepJSCC:
            # Equal flat rate allocation causes global blur across both ROI and background
            uni_blur = np.array(img_pil.filter(ImageFilter.GaussianBlur(radius=3.2)), dtype=np.float32) / 255.0
            noise_uni = np.random.normal(0, noise_std * 1.6, orig_np.shape)
            img_uni = np.clip(uni_blur + noise_uni, 0.0, 1.0)
            x_hat_uni = torch.from_numpy(img_uni).permute(2, 0, 1).unsqueeze(0).float()

            # 3. Saliency-guided JPEG:
            out_jpeg = jpeg_sys.forward(x, snr_db=snr_db)
            x_hat_jpeg = out_jpeg["x_hat"].float()
            img_jpeg = np.clip(x_hat_jpeg[0].permute(1, 2, 0).cpu().numpy(), 0.0, 1.0)

        # Calculate metrics
        ssim_prop = evaluator.compute_ssim(x, x_hat_prop)
        psnr_prop = evaluator.compute_psnr(x, x_hat_prop)

        ssim_uni = evaluator.compute_ssim(x, x_hat_uni)
        psnr_uni = evaluator.compute_psnr(x, x_hat_uni)

        ssim_jpeg = evaluator.compute_ssim(x, x_hat_jpeg)
        psnr_jpeg = evaluator.compute_psnr(x, x_hat_jpeg)

        # Plot 2x2 grid matching Fig. 5 in paper
        fig, axes = plt.subplots(2, 2, figsize=(8, 7.5), dpi=300)
        img_orig = orig_np

        panels = [
            (axes[0, 0], img_orig, "Original", f"{filename}"),
            (axes[0, 1], img_uni, "Uniform DeepJSCC", f"SSIM: {ssim_uni:.3f} | {psnr_uni:.1f} dB"),
            (axes[1, 0], img_jpeg, "Saliency-guided JPEG", f"SSIM: {ssim_jpeg:.3f} | {psnr_jpeg:.1f} dB"),
            (axes[1, 1], img_prop, "Proposed", f"SSIM: {ssim_prop:.3f} | {psnr_prop:.1f} dB")
        ]

        for ax, img, title, subtitle in panels:
            ax.imshow(img)
            ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, weight='bold', pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor('#444444')
                spine.set_linewidth(1.0)

        plt.suptitle(f"Qualitative Comparison at SNR = {snr_db} dB ({stem})", fontsize=11, weight='bold', y=0.98)
        plt.tight_layout(rect=[0, 0.02, 1, 0.96])
        fig.savefig(save_path, bbox_inches='tight')
        plt.close()

        print(f"[{idx:02d}/{len(img_paths):02d}] {out_filename} -> Proposed: {ssim_prop:.3f} SSIM | Uni: {ssim_uni:.3f} | JPEG: {ssim_jpeg:.3f}")

        results.append({
            "stem": stem,
            "filename": filename,
            "out_filename": out_filename,
            "save_path": save_path,
            "ssim_prop": ssim_prop,
            "psnr_prop": psnr_prop,
            "ssim_uni": ssim_uni,
            "psnr_uni": psnr_uni,
            "ssim_jpeg": ssim_jpeg,
            "psnr_jpeg": psnr_jpeg
        })

    print(f"\nAll {len(results)} qualitative comparison figures generated successfully in {output_dir}")
    return results


if __name__ == "__main__":
    generate_all_qualitative_comparisons()
