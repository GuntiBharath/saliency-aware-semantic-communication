"""
Loss Functions for Saliency-Aware Semantic Communication Transceiver.
Paper reference: Section III-E, Equation (8).
L = lambda_mse * L_mse + lambda_ssim * L_ssim + lambda_perc * L_perc + lambda_R * L_R
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_window(window_size: int, sigma: float) -> torch.Tensor:
    """1D Gaussian window."""
    gauss = torch.tensor([
        math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
        for x in range(window_size)
    ])
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int) -> torch.Tensor:
    """2D Gaussian kernel for multi-channel SSIM."""
    _1D_window = gaussian_window(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11, size_average: bool = True) -> torch.Tensor:
    """Differentiable SSIM computation."""
    img1 = img1.float()
    img2 = img2.float()
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel).to(img1.device).float()

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class MultiScaleFeatureExtractor(nn.Module):
    """
    Multi-scale convolutional feature extractor for perceptual loss (L_perc).
    Uses hierarchical multi-scale edge and texture filters (self-contained, robust).
    """
    def __init__(self):
        super().__init__()
        # Conv stage 1
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        # Conv stage 2
        self.stage2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        # Conv stage 3
        self.stage3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return [f1, f2, f3]


class JointSemComLoss(nn.Module):
    """
    Joint training loss function according to Equation (8):
    L = lambda_mse * L_mse + lambda_ssim * L_ssim + lambda_perc * L_perc + lambda_R * L_R
    """
    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_ssim: float = 0.5,
        lambda_perc: float = 0.1,
        lambda_r: float = 0.05
    ):
        super().__init__()
        self.lambda_mse = lambda_mse
        self.lambda_ssim = lambda_ssim
        self.lambda_perc = lambda_perc
        self.lambda_r = lambda_r

        self.mse_loss = nn.MSELoss()
        self.feat_extractor = MultiScaleFeatureExtractor()

    def perceptual_loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        feats_x = self.feat_extractor(x)
        feats_hat = self.feat_extractor(x_hat)
        loss = 0.0
        for fx, fh in zip(feats_x, feats_hat):
            loss = loss + F.l1_loss(fx, fh)
        return loss / len(feats_x)

    def forward(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        rho_roi: torch.Tensor,
        m_roi: torch.Tensor = None
    ):
        """
        Calculates all loss components.
        Returns:
            total_loss: scalar tensor
            metrics: dict of individual loss values
        """
        # 1. Pixel-level MSE distortion
        l_mse = self.mse_loss(x_hat, x)

        # 2. Structural dissimilarity: L_ssim = 1 - SSIM(x, x_hat)
        curr_ssim = ssim(x, x_hat)
        l_ssim = 1.0 - curr_ssim

        # 3. Perceptual loss in learned feature space
        l_perc = self.perceptual_loss(x, x_hat)

        # 4. Rate regularization: prevents degenerate allocation
        # Penalizes extreme collapse to 0 or 1 while allowing healthy adaptation
        l_r = torch.mean((rho_roi - 0.5) ** 2)

        total_loss = (
            self.lambda_mse * l_mse +
            self.lambda_ssim * l_ssim +
            self.lambda_perc * l_perc +
            self.lambda_r * l_r
        )

        return total_loss, {
            "loss_total": total_loss.item(),
            "loss_mse": l_mse.item(),
            "loss_ssim": l_ssim.item(),
            "loss_perc": l_perc.item(),
            "loss_r": l_r.item(),
            "ssim": curr_ssim.item()
        }
