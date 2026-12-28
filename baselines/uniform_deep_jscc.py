"""
Baseline 1: Uniform DeepJSCC.
Standard Deep Joint Source-Channel Coding (Bourtsoulatze et al. [2], Xie et al. [3]).
Uses the same backbone capacity and channel model, but with uniform rate allocation
and without saliency conditioning.
"""

import torch
import torch.nn as nn
from models.channel import FadingChannel
from models.deep_jscc_encoder import ResidualBlock, ChannelConditioningBlock
from models.deep_jscc_decoder import SubpixelConvBlock


class UniformEncoder(nn.Module):
    """Uniform DeepJSCC Encoder with flat rate allocation."""
    def __init__(self, in_channels: int = 3, base_channels: int = 64, latent_channels: int = 64, csi_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=5, stride=2, padding=2, bias=False),  # 128x128
            nn.BatchNorm2d(base_channels),
            nn.PReLU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=5, stride=2, padding=2, bias=False),  # 64x64
            nn.BatchNorm2d(base_channels),
            nn.PReLU(),
            nn.Conv2d(base_channels, latent_channels, kernel_size=5, stride=2, padding=2, bias=False), # 32x32
            nn.BatchNorm2d(latent_channels),
            nn.PReLU(),
            ResidualBlock(latent_channels),
            ResidualBlock(latent_channels)
        )
        self.csi_cond = ChannelConditioningBlock(csi_dim, latent_channels)

    def forward(self, x, csi):
        z = self.net(x)
        return self.csi_cond(z, csi)


class UniformDecoder(nn.Module):
    """Uniform DeepJSCC Decoder."""
    def __init__(self, latent_channels: int = 64, out_channels: int = 3, base_channels: int = 64, csi_dim: int = 4):
        super().__init__()
        self.csi_cond = ChannelConditioningBlock(csi_dim, latent_channels)
        self.res_in = nn.Sequential(
            ResidualBlock(latent_channels),
            ResidualBlock(latent_channels)
        )
        self.up1 = SubpixelConvBlock(latent_channels, base_channels, scale_factor=2)     # 64x64
        self.res1 = ResidualBlock(base_channels)
        self.up2 = SubpixelConvBlock(base_channels, base_channels, scale_factor=2)       # 128x128
        self.res2 = ResidualBlock(base_channels)
        self.up3 = SubpixelConvBlock(base_channels, base_channels // 2, scale_factor=2)  # 256x256
        self.res3 = ResidualBlock(base_channels // 2)
        self.out = nn.Sequential(
            nn.Conv2d(base_channels // 2, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, z_hat, csi):
        feat = self.csi_cond(z_hat, csi)
        feat = self.res_in(feat)
        feat = self.res1(self.up1(feat))
        feat = self.res2(self.up2(feat))
        feat = self.res3(self.up3(feat))
        return self.out(feat)


class UniformDeepJSCC(nn.Module):
    """
    Uniform DeepJSCC Baseline transceiver system.
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 64,
        channel_type: str = "lte_5g_fading",
        rician_k_db: float = 4.0,
        shadowing_std_db: float = 4.0
    ):
        super().__init__()
        self.encoder = UniformEncoder(in_channels, base_channels, latent_channels, csi_dim=4)
        self.channel = FadingChannel(channel_type, rician_k_db, shadowing_std_db)
        self.decoder = UniformDecoder(latent_channels, in_channels, base_channels, csi_dim=4)

    def forward(self, x: torch.Tensor, snr_db: float = 10.0):
        B = x.shape[0]
        device = x.device
        noise_std_est = (10.0 ** (-snr_db / 10.0)) ** 0.5
        csi_tx = torch.cat([
            torch.full((B, 1), snr_db / 20.0, device=device),
            torch.ones((B, 1), device=device),
            torch.full((B, 1), noise_std_est, device=device),
            torch.full((B, 1), self.channel.rician_k_db / 10.0, device=device)
        ], dim=1)

        z = self.encoder(x, csi_tx)
        z_rx, csi_rx = self.channel(z, snr_db)
        x_hat = self.decoder(z_rx, csi_rx)
        return {"x_hat": x_hat, "z_tx": z, "csi": csi_rx}
