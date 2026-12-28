"""
Saliency-Aware DeepJSCC Encoder.
Paper reference: Section III-C.
Three-branch architecture:
1. Shared feature extractor with multi-scale saliency concatenation.
2. ROI branch with masked convolutions & soft spatial attention.
3. RONI branch with masked convolutions & aggressive compression.
4. Channel-conditioning block modulating features with CSI.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual convolutional block with pre-activation."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        return x + self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))


class SpatialAttention(nn.Module):
    """Soft spatial attention mechanism."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        att = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * att


class MaskedConvBlock(nn.Module):
    """Masked convolution block conditioned on spatial importance mask."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.att = SpatialAttention()

    def forward(self, x, mask):
        # Downsample mask to match feature resolution if necessary
        if mask.shape[2:] != x.shape[2:]:
            m = F.interpolate(mask, size=x.shape[2:], mode='bilinear', align_corners=False)
        else:
            m = mask
        # Mask conditioning
        x_masked = x * m
        out = self.act(self.bn1(self.conv1(x_masked)))
        out = self.bn2(self.conv2(out))
        out = self.att(out)
        return x + out


class ChannelConditioningBlock(nn.Module):
    """Modulates feature statistics with Channel State Information (CSI) via FiLM."""
    def __init__(self, csi_dim: int, channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(csi_dim, channels),
            nn.PReLU(),
            nn.Linear(channels, channels * 2)
        )

    def forward(self, x, csi):
        # csi: [B, csi_dim]
        gamma_beta = self.mlp(csi)  # [B, 2 * channels]
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta


class SaliencyAwareDeepJSCCEncoder(nn.Module):
    """
    Saliency-Aware DeepJSCC Encoder.
    z = f_theta(x, m_ROI, m_RONI, c)
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 64,
        csi_dim: int = 4
    ):
        super().__init__()
        self.latent_channels = latent_channels

        # 1. Shared Feature Extractor
        # Concatenates input image x [3 channels] with soft saliency map m [1 channel] -> 4 channels
        self.shared_in = nn.Sequential(
            nn.Conv2d(in_channels + 1, base_channels, kernel_size=5, stride=2, padding=2, bias=False),  # 128x128
            nn.BatchNorm2d(base_channels),
            nn.PReLU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=5, stride=2, padding=2, bias=False),    # 64x64
            nn.BatchNorm2d(base_channels),
            nn.PReLU(),
            nn.Conv2d(base_channels, base_channels, kernel_size=5, stride=2, padding=2, bias=False),    # 32x32
            nn.BatchNorm2d(base_channels),
            nn.PReLU(),
        )
        self.shared_res = ResidualBlock(base_channels)

        # 2. ROI Branch (Preserves high-capacity representation for salient foreground)
        self.roi_masked_conv = MaskedConvBlock(base_channels)
        self.roi_res = ResidualBlock(base_channels)
        self.roi_proj = nn.Conv2d(base_channels, latent_channels, kernel_size=3, padding=1)

        # 3. RONI Branch (Applies aggressive compression to non-salient background)
        self.roni_masked_conv = MaskedConvBlock(base_channels)
        self.roni_bottleneck = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, kernel_size=1),
            nn.PReLU(),
            nn.Conv2d(base_channels // 2, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels)
        )
        self.roni_proj = nn.Conv2d(base_channels, latent_channels, kernel_size=3, padding=1)

        # 4. Feature Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(latent_channels * 2, latent_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.PReLU(),
            ResidualBlock(latent_channels)
        )

        # 5. Channel Conditioning Block (CSI modulation)
        self.csi_cond = ChannelConditioningBlock(csi_dim, latent_channels)

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        m_roi: torch.Tensor,
        m_roni: torch.Tensor,
        csi: torch.Tensor
    ):
        """
        Forward pass.
        Args:
            x: Input image [B, 3, H, W]
            m: Saliency map [B, 1, H, W]
            m_roi: Binary ROI mask [B, 1, H, W]
            m_roni: Binary RONI mask [B, 1, H, W]
            csi: Channel state information [B, 4]
        Returns:
            z_roi: ROI-guided latent representation [B, latent_channels, H_z, W_z]
            z_roni: RONI-guided latent representation [B, latent_channels, H_z, W_z]
            z_fused: Channel-conditioned merged latent [B, latent_channels, H_z, W_z]
        """
        # Multi-scale saliency concatenation at input
        x_with_saliency = torch.cat([x, m], dim=1)  # [B, 4, H, W]
        base_features = self.shared_in(x_with_saliency)  # [B, C, 32, 32]
        base_features = self.shared_res(base_features)

        # ROI branch
        f_roi = self.roi_masked_conv(base_features, m_roi)
        f_roi = self.roi_res(f_roi)
        z_roi = self.roi_proj(f_roi)

        # RONI branch
        f_roni = self.roni_masked_conv(base_features, m_roni)
        f_roni = self.roni_bottleneck(f_roni)
        z_roni = self.roni_proj(f_roni)

        # Merged representation
        z_fused = self.fusion(torch.cat([z_roi, z_roni], dim=1))

        # Modulate feature statistics with CSI
        z_fused = self.csi_cond(z_fused, csi)

        return z_roi, z_roni, z_fused
