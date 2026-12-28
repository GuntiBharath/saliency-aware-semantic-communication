"""
Wireless Channel Simulation Module.
Supports LTE and 5G fading channels (log-normal shadowing + Rician/Rayleigh small-scale fading + AWGN),
power normalization, and CSI estimation.
Paper reference: Section III-A, IV-A, Eq. (4).
"""

import math
import torch
import torch.nn as nn


class FadingChannel(nn.Module):
    """
    LTE/5G composite fading wireless channel simulator.
    Model: z_hat = h * z + n
    - Large-scale fading: Log-normal shadowing (dB std dev = shadowing_std_db)
    - Small-scale fading: Rician fading with K-factor (transition to Rayleigh when K=0)
    - Additive noise: AWGN with variance sigma^2 = 10^(-SNR/10)
    - Power normalization: E[||z||^2] / K <= 1
    """
    def __init__(
        self,
        channel_type: str = "lte_5g_fading",
        rician_k_db: float = 4.0,
        shadowing_std_db: float = 4.0
    ):
        super().__init__()
        self.channel_type = channel_type
        self.rician_k_db = rician_k_db
        self.shadowing_std_db = shadowing_std_db

    @staticmethod
    def power_normalize(z: torch.Tensor) -> torch.Tensor:
        """
        Normalize transmitted latent symbol power: E[||z||^2] / K = 1.
        z shape: [B, C, H, W] or [B, K]
        """
        B = z.shape[0]
        # Calculate per-sample root-mean-square power
        z_flat = z.view(B, -1)
        k_dim = z_flat.shape[1]
        energy = torch.sum(z_flat ** 2, dim=1, keepdim=True)  # [B, 1]
        scale = torch.sqrt(float(k_dim) / (energy + 1e-8))     # [B, 1]
        # Reshape scale back to match z
        scale_reshaped = scale.view(B, *([1] * (z.dim() - 1)))
        return z * scale_reshaped

    def sample_channel_gain(self, batch_size: int, device: torch.device):
        """
        Samples channel gain h = h_large * h_small for LTE/5G.
        Returns:
            h_real: [B, 1, 1, 1]
            h_imag: [B, 1, 1, 1]
            h_mag: [B, 1, 1, 1]
        """
        if self.channel_type == "awgn":
            h_real = torch.ones(batch_size, 1, 1, 1, device=device)
            h_imag = torch.zeros(batch_size, 1, 1, 1, device=device)
            h_mag = torch.ones(batch_size, 1, 1, 1, device=device)
            return h_real, h_imag, h_mag

        # 1. Large-scale log-normal shadowing (LTE / 5G 3GPP TR 38.901)
        xi = torch.randn(batch_size, 1, 1, 1, device=device) * self.shadowing_std_db
        h_shadow_linear = 10.0 ** (xi / 20.0)

        # 2. Small-scale fading
        if self.channel_type == "rayleigh":
            # Rayleigh: CN(0, 1)
            h_re = torch.randn(batch_size, 1, 1, 1, device=device) / math.sqrt(2.0)
            h_im = torch.randn(batch_size, 1, 1, 1, device=device) / math.sqrt(2.0)
        else:
            # Rician fading (LTE/5G Line-of-Sight microcell)
            k_lin = 10.0 ** (self.rician_k_db / 10.0)
            mu = math.sqrt(k_lin / (k_lin + 1.0))
            sigma_sc = math.sqrt(1.0 / (2.0 * (k_lin + 1.0)))
            # Random phase for dominant LoS path
            theta_0 = torch.rand(batch_size, 1, 1, 1, device=device) * 2.0 * math.pi
            h_re = mu * torch.cos(theta_0) + torch.randn(batch_size, 1, 1, 1, device=device) * sigma_sc
            h_im = mu * torch.sin(theta_0) + torch.randn(batch_size, 1, 1, 1, device=device) * sigma_sc

        # Composite channel gain
        h_real = h_shadow_linear * h_re
        h_imag = h_shadow_linear * h_im
        h_mag = torch.sqrt(h_real ** 2 + h_imag ** 2 + 1e-8)

        # Normalize average gain to preserve target SNR scaling
        mean_mag = h_mag.mean() + 1e-8
        h_real = h_real / mean_mag
        h_imag = h_imag / mean_mag
        h_mag = h_mag / mean_mag

        return h_real, h_imag, h_mag

    def forward(self, z: torch.Tensor, snr_db: float):
        """
        Transmit latent vector z through fading channel with given SNR.
        Args:
            z: [B, C, H, W] latent features
            snr_db: Signal-to-Noise Ratio in dB
        Returns:
            z_hat: Received and equalized latent symbols [B, C, H, W]
            csi: Channel state information tensor [B, 4]
                 [normalized_snr, channel_gain_mag, noise_std, rician_k_norm]
        """
        B = z.shape[0]
        device = z.device

        # Power normalize transmitted symbols
        z_norm = self.power_normalize(z)

        # Sample channel
        h_real, h_imag, h_mag = self.sample_channel_gain(B, device)

        # Noise standard deviation per dimension
        # SNR = 10 * log10(P_signal / sigma_noise^2) with P_signal = 1
        noise_std = math.sqrt(10.0 ** (-snr_db / 10.0))
        noise = torch.randn_like(z_norm) * noise_std

        # Channel transmission: z_rx = h * z_norm + n
        # Treating z as real-valued baseband symbols
        z_rx = h_mag * z_norm + noise

        # MMSE channel equalization at receiver
        # w_mmse = h* / (|h|^2 + sigma^2)
        mmse_weight = h_mag / (h_mag ** 2 + noise_std ** 2 + 1e-6)
        z_equalized = mmse_weight * z_rx

        # Channel State Information (CSI) representation
        q_snr = torch.full((B, 1), snr_db / 20.0, device=device)
        h_rep = h_mag.view(B, 1)
        sigma_rep = torch.full((B, 1), noise_std, device=device)
        k_rep = torch.full((B, 1), self.rician_k_db / 10.0, device=device)
        csi = torch.cat([q_snr, h_rep, sigma_rep, k_rep], dim=1)  # [B, 4]

        return z_equalized, csi
