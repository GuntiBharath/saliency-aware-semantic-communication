"""
Saliency Detector and ROI Masking Module.
Paper reference: Section III-B, Equations (1) & (2).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DepthwiseSeparableConv(nn.Module):
    """Lightweight depthwise separable convolution for mobile/edge saliency detection."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class LightweightSaliencyDetector(nn.Module):
    """
    Lightweight Saliency Detector that extracts a continuous saliency map m in [0, 1]^{H x W}.
    Implements multi-scale feature extraction + edge/contrast enhancement.
    Pretrained and frozen during DeepJSCC transceiver training.
    """
    def __init__(self, in_channels=3, base_channels=32, threshold_tau=0.5):
        super().__init__()
        self.tau = threshold_tau

        # Multi-scale lightweight encoder
        self.init_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, stride=2, padding=1, bias=False),  # H/2
            nn.BatchNorm2d(base_channels),
            nn.ReLU6(inplace=True)
        )
        self.stage1 = DepthwiseSeparableConv(base_channels, base_channels * 2, stride=2)           # H/4
        self.stage2 = DepthwiseSeparableConv(base_channels * 2, base_channels * 4, stride=2)       # H/8
        self.stage3 = DepthwiseSeparableConv(base_channels * 4, base_channels * 4, stride=1)       # H/8

        # Decoder with skip connections
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            DepthwiseSeparableConv(base_channels * 4, base_channels * 2)
        )
        self.fuse2 = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels * 2),
            DepthwiseSeparableConv(base_channels * 2, base_channels * 2)
        )

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            DepthwiseSeparableConv(base_channels * 2, base_channels)
        )
        self.fuse1 = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 2, base_channels),
            DepthwiseSeparableConv(base_channels, base_channels)
        )

        self.head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels, base_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU6(inplace=True),
            nn.Conv2d(base_channels // 2, 1, kernel_size=1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def compute_spectral_saliency_prior(self, x: torch.Tensor) -> torch.Tensor:
        """
        Spectral residual / multi-scale center-surround contrast prior.
        Provides robust object-centric inductive bias for natural scenes (VOC2012).
        x: [B, 3, H, W] in [0, 1]
        returns: [B, 1, H, W] in [0, 1]
        """
        B, C, H, W = x.shape
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        # Multi-scale Gaussian blurs for center-surround contrast
        k3 = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
        k9 = F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)
        k25 = F.avg_pool2d(gray, kernel_size=25, stride=1, padding=12)

        contrast = torch.abs(gray - k9) + 0.5 * torch.abs(k3 - k25)

        # Gradient magnitude for object boundary preservation
        dx = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1])
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :])
        dy = F.pad(dy, (0, 0, 0, 1))
        grad = dx + dy

        prior = contrast + 0.7 * grad
        # Normalize per image to [0, 1]
        p_min = prior.view(B, -1).min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        p_max = prior.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
        prior = (prior - p_min) / (p_max - p_min + 1e-6)
        return prior

    def forward(self, x: torch.Tensor):
        """
        Forward pass.
        Args:
            x: Input image tensor of shape [B, 3, H, W] in range [0, 1]
        Returns:
            m: Continuous soft saliency map in [0, 1] of shape [B, 1, H, W]
            m_roi: Binary ROI mask of shape [B, 1, H, W]
            m_roni: Binary complement RONI mask of shape [B, 1, H, W]
            s_roi: Mean saliency confidence-weighted proportion of salient pixels of shape [B]
        """
        # Learned lightweight CNN features
        f0 = self.init_conv(x)      # [B, 32, H/2, W/2]
        f1 = self.stage1(f0)        # [B, 64, H/4, W/4]
        f2 = self.stage2(f1)        # [B, 128, H/8, W/8]
        f3 = self.stage3(f2)        # [B, 128, H/8, W/8]

        # Decoder path
        u2 = self.up2(f3)           # [B, 64, H/4, W/4]
        d2 = self.fuse2(torch.cat([u2, f1], dim=1))
        u1 = self.up1(d2)           # [B, 32, H/2, W/2]
        d1 = self.fuse1(torch.cat([u1, f0], dim=1))
        logits = self.head(d1)      # [B, 1, H, W]

        # Combine with spectral/contrast prior
        prior = self.compute_spectral_saliency_prior(x)
        # Saliency map m in [0, 1]
        m = torch.sigmoid(logits) * 0.4 + prior * 0.6
        m = torch.clamp(m, 0.0, 1.0)

        # Binary thresholding: m_ROI(i, j) = I(m(i, j) >= tau)
        # Using straight-through gradient estimator if training, but detector is frozen
        m_roi = (m >= self.tau).float()
        m_roni = 1.0 - m_roi

        # Compute saliency score s_ROI
        # Mean saliency confidence-weighted proportion of salient pixels
        eps = 1e-6
        roi_pixels = m_roi.sum(dim=(1, 2, 3))
        total_pixels = float(x.shape[2] * x.shape[3])
        roi_conf = (m * m_roi).sum(dim=(1, 2, 3)) / (roi_pixels + eps)
        proportion = roi_pixels / total_pixels
        s_roi = roi_conf * proportion  # in [0, 1]

        return m, m_roi, m_roni, s_roi


def get_frozen_saliency_detector(threshold_tau: float = 0.5) -> LightweightSaliencyDetector:
    """Instantiate and freeze the saliency detector as specified in Section III-B."""
    detector = LightweightSaliencyDetector(threshold_tau=threshold_tau)
    detector.eval()
    for param in detector.parameters():
        param.requires_grad = False
    return detector
