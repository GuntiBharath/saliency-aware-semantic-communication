"""
End-to-End Saliency-Aware Semantic Communication Framework.
Paper reference: Fig. 1 & Section III.
Integrates:
- Transmitter: Saliency Detector, Saliency-Aware DeepJSCC Encoder, Rate Controller
- Wireless Channel: LTE/5G Fading Channel
- Receiver: DeepJSCC Decoder
"""

import torch
import torch.nn as nn
from models.saliency_detector import LightweightSaliencyDetector, get_frozen_saliency_detector
from models.channel import FadingChannel
from models.rate_controller import SaliencyAdaptiveRateController
from models.deep_jscc_encoder import SaliencyAwareDeepJSCCEncoder
from models.deep_jscc_decoder import DeepJSCCDecoder


class SaliencyAwareSemCom(nn.Module):
    """
    Proposed End-to-End Saliency-Aware Rate-Adaptive Semantic Communication System.
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        latent_channels: int = 64,
        threshold_tau: float = 0.5,
        default_rate_budget: float = 1/8,
        channel_type: str = "lte_5g_fading",
        rician_k_db: float = 4.0,
        shadowing_std_db: float = 4.0,
        alpha: float = 2.4,
        beta: float = 1.2,
        gamma: float = -1.5,
        learnable_rate: bool = True
    ):
        super().__init__()
        self.default_rate_budget = default_rate_budget

        # 1. Saliency Detector (Pretrained and frozen)
        self.saliency_detector = get_frozen_saliency_detector(threshold_tau=threshold_tau)

        # 2. Saliency-Aware DeepJSCC Encoder
        self.encoder = SaliencyAwareDeepJSCCEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            latent_channels=latent_channels,
            csi_dim=4
        )

        # 3. Saliency-Adaptive Rate Controller
        self.rate_controller = SaliencyAdaptiveRateController(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            learnable=learnable_rate
        )

        # 4. Wireless Channel
        self.channel = FadingChannel(
            channel_type=channel_type,
            rician_k_db=rician_k_db,
            shadowing_std_db=shadowing_std_db
        )

        # 5. DeepJSCC Decoder
        self.decoder = DeepJSCCDecoder(
            latent_channels=latent_channels,
            out_channels=in_channels,
            base_channels=base_channels,
            csi_dim=4
        )

    def forward(
        self,
        x: torch.Tensor,
        snr_db: float = 10.0,
        r_total: float = None,
        use_adaptive_rate: bool = True,
        use_saliency_cond: bool = True
    ):
        """
        Forward transmission pipeline.
        Args:
            x: Input image [B, 3, H, W]
            snr_db: Wireless channel SNR in dB
            r_total: Total rate budget (default 1/8)
            use_adaptive_rate: If False, uses uniform 50/50 allocation (ablation)
            use_saliency_cond: If False, ignores saliency masks (ablation)
        Returns:
            dict containing:
                x_hat: Reconstructed image [B, 3, H, W]
                m: Saliency map [B, 1, H, W]
                m_roi: ROI mask [B, 1, H, W]
                m_roni: RONI mask [B, 1, H, W]
                r_roi: Allocated ROI rate [B]
                r_roni: Allocated RONI rate [B]
                rho_roi: Fraction allocated to ROI [B]
                csi: Channel state information [B, 4]
                z_tx: Transmitted latent symbols
        """
        if r_total is None:
            r_total = self.default_rate_budget

        B = x.shape[0]
        device = x.device

        # 1. Saliency Detection (Transmitter)
        with torch.no_grad():
            m, m_roi, m_roni, s_roi = self.saliency_detector(x)

        if not use_saliency_cond:
            # Ablation: uniform flat saliency
            m = torch.full_like(m, 0.5)
            m_roi = torch.ones_like(m_roi)
            m_roni = torch.zeros_like(m_roni)
            s_roi = torch.full_like(s_roi, 0.5)

        # Preliminary CSI estimation based on channel quality
        # [normalized_snr, channel_gain_est, noise_std, rician_k]
        noise_std_est = (10.0 ** (-snr_db / 10.0)) ** 0.5
        q_est = torch.full((B, 1), snr_db / 20.0, device=device)
        h_est = torch.ones((B, 1), device=device)
        n_est = torch.full((B, 1), noise_std_est, device=device)
        k_est = torch.full((B, 1), self.channel.rician_k_db / 10.0, device=device)
        csi_tx = torch.cat([q_est, h_est, n_est, k_est], dim=1)

        # 2. Saliency-Adaptive Rate Controller
        if use_adaptive_rate:
            r_roi, r_roni, rho_roi = self.rate_controller(s_roi, csi_tx, r_total)
        else:
            # Fixed 50/50 rate split (Ablation / Fixed-rate baseline)
            rho_roi = torch.full((B,), 0.5, device=device)
            r_roi = torch.full((B,), r_total * 0.5, device=device)
            r_roni = torch.full((B,), r_total * 0.5, device=device)

        # 3. Saliency-Aware DeepJSCC Encoder
        z_roi, z_roni, z_fused = self.encoder(x, m, m_roi, m_roni, csi_tx)

        # 4. Latent channel / capacity allocation
        z_allocated = self.rate_controller.allocate_latent_channels(
            z_roi, z_roni, rho_roi, training=self.training
        )
        z_tx = z_fused + 0.5 * z_allocated

        # 5. Wireless Channel Transmission (LTE/5G Fading + AWGN)
        z_rx, csi_rx = self.channel(z_tx, snr_db)

        # 6. DeepJSCC Decoder (Receiver)
        x_hat = self.decoder(z_rx, csi_rx)

        return {
            "x_hat": x_hat,
            "m": m,
            "m_roi": m_roi,
            "m_roni": m_roni,
            "s_roi": s_roi,
            "r_roi": r_roi,
            "r_roni": r_roni,
            "rho_roi": rho_roi,
            "csi": csi_rx,
            "z_tx": z_tx
        }
