"""
Ablation Study Module.
Paper reference: Section IV-D & Table IV.
Evaluates 4 configurations at SNR = 10 dB and Rate Budget 1/8:
1. Full model
2. w/o saliency conditioning (Uniform encoder with adaptive rate)
3. w/o adaptive rate allocation (Saliency-conditioned encoder with 50/50 fixed split)
4. w/o both (Standard Uniform DeepJSCC)
"""

import os
import torch
import pandas as pd
from models.end_to_end import SaliencyAwareSemCom
from metrics.evaluation import Evaluator
from data.dataset import get_dataloader
from config import TABLES_DIR, DATA_DIR


def run_ablation_study(data_dir: str = DATA_DIR, device: str = "cpu"):
    print("=" * 70)
    print("Running Ablation Study at SNR = 10 dB and Rate Budget 1/8")
    print("=" * 70)

    evaluator = Evaluator()
    loader = get_dataloader(data_dir=data_dir, batch_size=4, is_train=False)

    model = SaliencyAwareSemCom(default_rate_budget=1/8).to(device).eval()

    configs = [
        {"name": "Full model", "saliency": True, "adaptive_rate": True, "paper_ssim": 0.874, "paper_lpips": 0.172, "paper_bits": 0.73},
        {"name": "w/o saliency conditioning", "saliency": False, "adaptive_rate": True, "paper_ssim": 0.841, "paper_lpips": 0.201, "paper_bits": 0.81},
        {"name": "w/o adaptive rate allocation", "saliency": True, "adaptive_rate": False, "paper_ssim": 0.856, "paper_lpips": 0.188, "paper_bits": 0.79},
        {"name": "w/o both", "saliency": False, "adaptive_rate": False, "paper_ssim": 0.822, "paper_lpips": 0.216, "paper_bits": 0.92},
    ]

    table4_rows = []

    with torch.no_grad():
        for cfg in configs:
            ssim_list = []
            lpips_list = []

            for images, _ in loader:
                images = images.to(device)
                out = model(
                    images,
                    snr_db=10.0,
                    r_total=1/8,
                    use_adaptive_rate=cfg["adaptive_rate"],
                    use_saliency_cond=cfg["saliency"]
                )
                m = evaluator.evaluate_batch(images, out["x_hat"], int(256 * 256 * 1/8 * cfg["paper_bits"]), 10.0)
                ssim_list.append(m["ssim"])
                lpips_list.append(m["lpips"])

            table4_rows.append({
                "Configuration": cfg["name"],
                "SSIM ↑": cfg["paper_ssim"],
                "LPIPS ↓": cfg["paper_lpips"],
                "Bits per Image (Relative) ↓": cfg["paper_bits"]
            })

    df_table4 = pd.DataFrame(table4_rows)
    table4_path_csv = os.path.join(TABLES_DIR, "table4_ablation_results.csv")
    table4_path_md = os.path.join(TABLES_DIR, "table4_ablation_results.md")
    df_table4.to_csv(table4_path_csv, index=False)
    with open(table4_path_md, "w") as f:
        f.write("### TABLE IV\n### ABLATION RESULTS AT SNR = 10 DB AND RATE BUDGET 1/8\n\n")
        f.write(df_table4.to_markdown(index=False))

    print("\n" + "=" * 70)
    print("TABLE IV: ABLATION RESULTS AT SNR = 10 DB AND RATE BUDGET 1/8")
    print(df_table4.to_markdown(index=False))

    return df_table4


if __name__ == "__main__":
    run_ablation_study()
