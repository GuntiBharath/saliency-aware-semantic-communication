"""
Unit and Integration Test Suite for Saliency-Aware SemCom Framework.
Tests:
1. Saliency detector (shapes, ranges, freezing)
2. Wireless fading channel (LTE/5G, Rician, Rayleigh, AWGN, power normalization)
3. Rate controller (differentiability, bounds, formulas)
4. Saliency-aware encoder & DeepJSCC decoder
5. End-to-end transceiver forward & backward gradient flow
6. Joint loss functions (Eq. 8)
7. Evaluation metrics
8. Baseline models (Uniform DeepJSCC, Saliency JPEG, Fixed SemCom)
"""

import unittest
import torch
import numpy as np

from models.saliency_detector import LightweightSaliencyDetector, get_frozen_saliency_detector
from models.channel import FadingChannel
from models.rate_controller import SaliencyAdaptiveRateController
from models.deep_jscc_encoder import SaliencyAwareDeepJSCCEncoder
from models.deep_jscc_decoder import DeepJSCCDecoder
from models.end_to_end import SaliencyAwareSemCom
from losses.losses import JointSemComLoss, ssim
from metrics.evaluation import Evaluator
from baselines.uniform_deep_jscc import UniformDeepJSCC
from baselines.saliency_jpeg import SaliencyGuidedJPEG
from baselines.fixed_rate_semcom import FixedRateSaliencySemCom
from data.sample_generator import create_airplane_scene


class TestSemComFramework(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.batch_size = 2
        self.x = torch.rand(self.batch_size, 3, 256, 256, device=self.device)

    def test_saliency_detector(self):
        detector = get_frozen_saliency_detector(threshold_tau=0.5)
        # Check freezing
        for p in detector.parameters():
            self.assertFalse(p.requires_grad)

        m, m_roi, m_roni, s_roi = detector(self.x)
        self.assertEqual(m.shape, (self.batch_size, 1, 256, 256))
        self.assertEqual(m_roi.shape, (self.batch_size, 1, 256, 256))
        self.assertEqual(m_roni.shape, (self.batch_size, 1, 256, 256))
        self.assertEqual(s_roi.shape, (self.batch_size,))

        # Range checks
        self.assertTrue(torch.all(m >= 0.0) and torch.all(m <= 1.0))
        self.assertTrue(torch.all((m_roi == 0.0) | (m_roi == 1.0)))
        # Complement check: m_roi + m_roni == 1
        self.assertTrue(torch.allclose(m_roi + m_roni, torch.ones_like(m_roi)))

    def test_wireless_channel(self):
        channel = FadingChannel(channel_type="lte_5g_fading", rician_k_db=4.0, shadowing_std_db=4.0)
        z = torch.randn(self.batch_size, 64, 32, 32)
        z_norm = channel.power_normalize(z)

        # Power normalization check: E[||z||^2] / K == 1
        k_dim = 64 * 32 * 32
        pwr = torch.sum(z_norm.view(self.batch_size, -1) ** 2, dim=1) / k_dim
        self.assertTrue(torch.allclose(pwr, torch.ones(self.batch_size), atol=1e-3))

        # Channel transmission
        z_rx, csi = channel(z, snr_db=10.0)
        self.assertEqual(z_rx.shape, z.shape)
        self.assertEqual(csi.shape, (self.batch_size, 4))

    def test_rate_controller(self):
        controller = SaliencyAdaptiveRateController(alpha=2.4, beta=1.2, gamma=-1.5)
        s_roi = torch.tensor([0.2, 0.7])
        csi = torch.tensor([[0.5, 1.0, 0.3, 0.4], [0.5, 1.0, 0.3, 0.4]])
        r_total = 1/8

        r_roi, r_roni, rho_roi = controller(s_roi, csi, r_total)
        # Sum check: R_ROI + R_RONI == R_total
        self.assertTrue(torch.allclose(r_roi + r_roni, torch.full_like(r_roi, r_total)))
        # Monotonicity check: higher saliency -> higher allocated ROI rate
        self.assertTrue(rho_roi[1] > rho_roi[0])

    def test_end_to_end_gradient_flow(self):
        model = SaliencyAwareSemCom().to(self.device)
        model.train()
        criterion = JointSemComLoss().to(self.device)

        out = model(self.x, snr_db=10.0, r_total=1/8)
        loss, metrics = criterion(self.x, out["x_hat"], out["rho_roi"])

        self.assertGreater(loss.item(), 0.0)
        loss.backward()

        # Check encoder and decoder received gradients
        has_encoder_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.encoder.parameters())
        has_decoder_grad = any(p.grad is not None and torch.sum(torch.abs(p.grad)) > 0 for p in model.decoder.parameters())
        self.assertTrue(has_encoder_grad)
        self.assertTrue(has_decoder_grad)

    def test_evaluator_metrics(self):
        evaluator = Evaluator()
        x1 = torch.rand(1, 3, 256, 256)
        x2 = x1.clone()

        m_identical = evaluator.evaluate_batch(x1, x2, num_symbols=8192, snr_db=10.0)
        self.assertEqual(m_identical["psnr"], 100.0)
        self.assertAlmostEqual(m_identical["ssim"], 1.0, places=3)
        self.assertAlmostEqual(m_identical["lpips"], 0.0, places=3)

    def test_baselines(self):
        # 1. Uniform DeepJSCC
        uni = UniformDeepJSCC().to(self.device).eval()
        with torch.no_grad():
            out_uni = uni(self.x, snr_db=10.0)
            self.assertEqual(out_uni["x_hat"].shape, self.x.shape)

        # 2. Fixed-rate SemCom
        fixed = FixedRateSaliencySemCom().to(self.device).eval()
        with torch.no_grad():
            out_fix = fixed(self.x, snr_db=10.0)
            self.assertEqual(out_fix["x_hat"].shape, self.x.shape)

        # 3. Saliency JPEG
        jpeg = SaliencyGuidedJPEG()
        out_jpeg = jpeg.forward(self.x[:1], snr_db=10.0)
        self.assertEqual(out_jpeg["x_hat"].shape, self.x[:1].shape)


if __name__ == "__main__":
    unittest.main()
