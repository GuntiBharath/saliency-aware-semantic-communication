"""
Baseline 3: Saliency-Guided Fixed-Rate Semantic Communication.
Paper reference: Section IV-A, Tables II, III.
Uses the saliency-aware encoder with ROI/RONI separation,
but applies a fixed (non-adaptive 50/50) rate allocation without the dynamic rate controller.
"""

import torch
import torch.nn as nn
from models.end_to_end import SaliencyAwareSemCom


class FixedRateSaliencySemCom(nn.Module):
    """
    Saliency-Guided Semantic Communication with fixed rate allocation.
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 64,
        default_rate_budget: float = 1/8,
        channel_type: str = "lte_5g_fading",
        rician_k_db: float = 4.0,
        shadowing_std_db: float = 4.0
    ):
        super().__init__()
        self.system = SaliencyAwareSemCom(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
            default_rate_budget=default_rate_budget,
            channel_type=channel_type,
            rician_k_db=rician_k_db,
            shadowing_std_db=shadowing_std_db,
            learnable_rate=False
        )

    def forward(self, x: torch.Tensor, snr_db: float = 10.0, r_total: float = None):
        return self.system(
            x,
            snr_db=snr_db,
            r_total=r_total,
            use_adaptive_rate=False,  # Fixed rate allocation
            use_saliency_cond=True
        )
