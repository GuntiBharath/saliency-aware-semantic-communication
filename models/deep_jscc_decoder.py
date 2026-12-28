"""
DeepJSCC Decoder Module.
Reconstructs original image x_hat from received channel symbols z_hat and CSI.
Paper reference: Section III-A, Eq. (5) & Section III-F.
Asymmetric design: Saliency detector is NOT required at the receiver.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.deep_jscc_encoder import ResidualBlock, ChannelConditioningBlock


class SubpixelConvBlock(nn.Module):
    """Sub-pixel convolution (PixelShuffle) block for artifact-free upsampling."""
    def __init__(self, in_ch: int, out_ch: int, scale_factor: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * (scale_factor ** 2), kernel_size=3, padding=1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.PReLU()

    def forward(self, x):
        return self.relu(self.bn(self.pixel_shuffle(self.conv(x))))


class DeepJSCCDecoder(nn.Module):
    """
    DeepJSCC Decoder: x_hat = g_phi(z_hat, c)
    Maps equalized latent symbols from 32x32 -> 256x256 image with 3 channels.
    """
    def __init__(
        self,
        latent_channels: int = 64,
        out_channels: int = 3,
        base_channels: int = 64,
        csi_dim: int = 4
    ):
        super().__init__()
        # CSI conditioning at receiver
        self.csi_cond = ChannelConditioningBlock(csi_dim, latent_channels)

        # Latent feature processing
        self.in_res = nn.Sequential(
            ResidualBlock(latent_channels),
            ResidualBlock(latent_channels)
        )

        # Progressive upsampling: 32x32 -> 64x64 -> 128x128 -> 256x256
        self.up1 = SubpixelConvBlock(latent_channels, base_channels, scale_factor=2)     # 64x64
        self.res1 = ResidualBlock(base_channels)

        self.up2 = SubpixelConvBlock(base_channels, base_channels, scale_factor=2)       # 128x128
        self.res2 = ResidualBlock(base_channels)

        self.up3 = SubpixelConvBlock(base_channels, base_channels // 2, scale_factor=2)  # 256x256
        self.res3 = ResidualBlock(base_channels // 2)

        # Reconstruction head
        self.out_conv = nn.Sequential(
            nn.Conv2d(base_channels // 2, base_channels // 2, kernel_size=3, padding=1),
            nn.PReLU(),
            nn.Conv2d(base_channels // 2, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()  # Bound reconstructed image to [0, 1]
        )

    def forward(self, z_hat: torch.Tensor, csi: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct image from received symbols.
        Args:
            z_hat: Received equalized latent symbols [B, C, H_z, W_z]
            csi: Channel state information [B, 4]
        Returns:
            x_hat: Reconstructed image [B, 3, H, W] in [0, 1]
        """
        # Modulate received symbols with CSI
        feat = self.csi_cond(z_hat, csi)
        feat = self.in_res(feat)

        # Upsampling stages
        feat = self.res1(self.up1(feat))
        feat = self.res2(self.up2(feat))
        feat = self.res3(self.up3(feat))

        # Reconstruct pixel space
        x_hat = self.out_conv(feat)
        return x_hat
