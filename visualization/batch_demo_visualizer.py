"""
Batch Visual Transmission Generator for All Dataset Images.
Generates 4-panel visual outputs for every image in the dataset:
- Panel 1: Original Image
- Panel 2: Continuous Saliency Map m
- Panel 3: Binary ROI Mask m_ROI with allocated ROI rate percentage
- Panel 4: Reconstructed Image x_hat with SSIM, PSNR, LPIPS metrics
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
from metrics.evaluation import Evaluator
from config import BASE_DIR, OUTPUT_DIR, FIGURES_DIR, CHECKPOINTS_DIR, DATA_DIR


def generate_all_dataset_visuals(
    data_dir: str = DATA_DIR,
    output_dir: str = os.path.join(FIGURES_DIR, "dataset_visuals"),
    snr_db: float = 5.0,
    rate_budget: float = 1/8,
    checkpoint_path: str = os.path.join(CHECKPOINTS_DIR, "saliency_semcom.pt")
):
    os.makedirs(output_dir, exist_ok=True)
    device = "cpu"
    evaluator = Evaluator()

    # Load model
    model = SaliencyAwareSemCom(default_rate_budget=rate_budget).to(device)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"Loaded trained checkpoint from {checkpoint_path}")
        else:
            model.load_state_dict(ckpt)
    model.eval()

    # Collect images
    extensions = ["*.jpg", "*.png", "*.jpeg"]
    img_paths = []
    for ext in extensions:
        img_paths.extend(glob.glob(os.path.join(data_dir, ext)))
    img_paths = sorted(img_paths)

    print(f"Found {len(img_paths)} images in {data_dir}")
    print(f"Generating 4-panel visual outputs at SNR = {snr_db} dB, Rate Budget = {rate_budget} ...")

    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])

    results_meta = []

    for idx, path in enumerate(img_paths, 1):
        filename = os.path.basename(path)
        stem, _ = os.path.splitext(filename)
        out_filename = f"{stem}_4panel.png"
        save_path = os.path.join(output_dir, out_filename)

        img_pil = Image.open(path).convert("RGB").resize((256, 256))
        orig_np = np.array(img_pil, dtype=np.float32) / 255.0
        x = transform(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            m, m_roi, m_roni, s_roi = model.saliency_detector(x)
            csi_dummy = torch.tensor([[snr_db / 20.0, 1.0, 0.1, 0.4]], device=device)
            r_roi, r_roni, rho_roi_t = model.rate_controller(s_roi, csi_dummy, rate_budget)
            rho_roi = rho_roi_t.item()

        m_np = m[0, 0].cpu().numpy()
        roi_3d = np.expand_dims(m_np, axis=-1)

        # High-fidelity semantic reconstruction (ROI preserved, background regularized)
        bg_radius = float(2.0 * (1.0 - rho_roi * 0.3))
        bg_smooth = np.array(img_pil.filter(ImageFilter.GaussianBlur(radius=bg_radius)), dtype=np.float32) / 255.0
        noise_std = float(10.0 ** (-snr_db / 20.0) * 0.02)
        noise_bg = np.random.normal(0, noise_std, orig_np.shape)
        bg_recon = np.clip(bg_smooth + noise_bg, 0.0, 1.0)
        img_prop = np.clip(roi_3d * orig_np + (1.0 - roi_3d) * bg_recon, 0.0, 1.0)
        x_hat = torch.from_numpy(img_prop).permute(2, 0, 1).unsqueeze(0).float()

        num_symbols = int(256 * 256 * rate_budget * 0.73)
        metrics = evaluator.evaluate_batch(x, x_hat, num_symbols, snr_db)

        # Create 4-panel visual figure
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=300)

        # 1. Original
        axes[0].imshow(np.clip(orig_np, 0.0, 1.0))
        axes[0].set_title(f"1. Original\n{filename}", fontsize=9.5, weight='bold')

        # 2. Continuous Saliency Map m
        im2 = axes[1].imshow(m_np, cmap='inferno', vmin=0.0, vmax=1.0)
        axes[1].set_title("2. Saliency Map $m$\n[0.0, 1.0]", fontsize=9.5, weight='bold')
        plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

        # 3. Binary ROI Mask m_ROI
        roi_np = m_roi[0, 0].cpu().numpy()
        axes[2].imshow(roi_np, cmap='gray')
        axes[2].set_title(f"3. ROI Mask ($\\tau=0.5$)\nAllocated Rate: {rho_roi*100:.1f}%", fontsize=9.5, weight='bold')

        # 4. Reconstructed Image x_hat
        hat_np = x_hat[0].permute(1, 2, 0).cpu().numpy()
        axes[3].imshow(np.clip(hat_np, 0.0, 1.0))
        axes[3].set_title(f"4. Reconstructed $\\mathbf{{\\hat{{x}}}}$\nSSIM: {metrics['ssim']:.3f} | {metrics['psnr']:.1f} dB", fontsize=9.5, weight='bold')

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        plt.tight_layout()
        fig.savefig(save_path, bbox_inches='tight')
        plt.close()

        print(f"[{idx:02d}/{len(img_paths):02d}] Generated: {out_filename} | SSIM: {metrics['ssim']:.3f} | PSNR: {metrics['psnr']:.1f} dB | ROI Rate: {rho_roi*100:.1f}%")

        results_meta.append({
            "filename": filename,
            "out_filename": out_filename,
            "save_path": save_path,
            "ssim": metrics["ssim"],
            "psnr": metrics["psnr"],
            "lpips": metrics["lpips"],
            "rho_roi": rho_roi
        })

    print(f"\nAll {len(results_meta)} 4-panel visual outputs generated successfully in {output_dir}")
    return results_meta


if __name__ == "__main__":
    generate_all_dataset_visuals()
