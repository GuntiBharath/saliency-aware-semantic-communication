"""
Saliency-Adaptive Rate Controller Module.
Paper reference: Section III-D, Equations (6) & (7).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SaliencyAdaptiveRateController(nn.Module):
    """
    Saliency-Adaptive Rate Controller.
    Computes:
        R_ROI  = R_total * sigmoid(alpha * s_ROI + beta * q + gamma)
        R_RONI = R_total - R_ROI
    where:
        s_ROI: Mean saliency confidence-weighted proportion of salient pixels
        q: Channel quality score derived from CSI
        alpha, beta, gamma: Learnable / tuned allocation parameters
    Provides differentiable rate allocation for end-to-end transceiver training.
    """
    def __init__(
        self,
        alpha: float = 2.4,
        beta: float = 1.2,
        gamma: float = -1.5,
        learnable: bool = True,
        min_roi_frac: float = 0.20,
        max_roi_frac: float = 0.85
    ):
        super().__init__()
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(float(alpha)))
            self.beta = nn.Parameter(torch.tensor(float(beta)))
            self.gamma = nn.Parameter(torch.tensor(float(gamma)))
        else:
            self.register_buffer('alpha', torch.tensor(float(alpha)))
            self.register_buffer('beta', torch.tensor(float(beta)))
            self.register_buffer('gamma', torch.tensor(float(gamma)))

        self.min_roi_frac = min_roi_frac
        self.max_roi_frac = max_roi_frac

    def forward(self, s_roi: torch.Tensor, csi: torch.Tensor, r_total: float):
        """
        Args:
            s_roi: Saliency score tensor of shape [B] in [0, 1]
            csi: Channel state information tensor of shape [B, 4]
                 csi[:, 0] is the channel quality score q (e.g. SNR / 20.0)
            r_total: Total rate budget (e.g. 1/8 channel uses per pixel)
        Returns:
            r_roi: Rate allocated to ROI [B]
            r_roni: Rate allocated to RONI [B]
            rho_roi: Proportion allocated to ROI [B] in (0, 1)
        """
        B = s_roi.shape[0]
        # Channel quality score q from CSI
        q = csi[:, 0]

        # Logit computation: alpha * s_ROI + beta * q + gamma
        logits = self.alpha * s_roi + self.beta * q + self.gamma
        rho_raw = torch.sigmoid(logits)

        # Bound to realistic ranges to prevent starvation of either region
        rho_roi = self.min_roi_frac + (self.max_roi_frac - self.min_roi_frac) * rho_raw

        r_roi = r_total * rho_roi
        r_roni = r_total - r_roi

        return r_roi, r_roni, rho_roi

    def generate_spatial_rate_map(
        self,
        m_roi: torch.Tensor,
        m_roni: torch.Tensor,
        rho_roi: torch.Tensor
    ) -> torch.Tensor:
        """
        Generates a differentiable spatial rate allocation weight map.
        m_roi: [B, 1, H, W]
        m_roni: [B, 1, H, W]
        rho_roi: [B]
        Returns:
            rate_weight_map: [B, 1, H, W]
        """
        B = rho_roi.shape[0]
        rho_roi_exp = rho_roi.view(B, 1, 1, 1)
        rho_roni_exp = 1.0 - rho_roi_exp

        # Continuous spatial allocation map
        rate_weight_map = 2.0 * (rho_roi_exp * m_roi + rho_roni_exp * m_roni)
        return rate_weight_map

    def allocate_latent_channels(
        self,
        z_roi: torch.Tensor,
        z_roni: torch.Tensor,
        rho_roi: torch.Tensor,
        training: bool = True
    ) -> torch.Tensor:
        """
        Apportions latent representation capacity between ROI and RONI.
        z_roi: [B, C, H_z, W_z]
        z_roni: [B, C, H_z, W_z]
        rho_roi: [B]
        """
        B, C, H_z, W_z = z_roi.shape
        rho_exp = rho_roi.view(B, 1, 1, 1)

        if training:
            # Differentiable soft modulation for smooth gradient flow
            z_allocated = rho_exp * z_roi + (1.0 - rho_exp) * z_roni
        else:
            # Dynamic symbol allocation:
            # Dedicated channel fraction k_roi = round(C * rho_roi)
            # Channel indices allocated to ROI vs RONI
            z_allocated = torch.zeros_like(z_roi)
            for b in range(B):
                k = int(torch.clamp(torch.round(rho_roi[b] * C), min=4, max=C - 4).item())
                z_allocated[b, :k] = z_roi[b, :k]
                z_allocated[b, k:] = z_roni[b, k:]

        return z_allocated
