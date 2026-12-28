"""
Evaluation Metrics Module.
Paper reference: Section IV-A, Tables II, III, IV.
Metrics:
- PSNR (dB)
- SSIM (Structural Similarity Index)
- LPIPS / Perceptual Dissimilarity
- Transmitted Bits per Image (and relative bits)
- Energy Efficiency (SSIM per Joule using transmit-power model)
"""

import math
import torch
import torch.nn.functional as F
import numpy as np
from losses.losses import ssim as torch_ssim, MultiScaleFeatureExtractor


class Evaluator:
    """
    Evaluator for Semantic Communication Image Transmission.
    """
    def __init__(
        self,
        tx_power_watt: float = 0.2,       # 200 mW
        bandwidth_hz: float = 10e6,       # 10 MHz
        circuit_power_watt: float = 0.1,  # 100 mW
        proc_time_sec: float = 0.015      # 15 ms processing per image
    ):
        self.tx_power = tx_power_watt
        self.bandwidth = bandwidth_hz
        self.circuit_power = circuit_power_watt
        self.proc_time = proc_time_sec
        self.feat_extractor = MultiScaleFeatureExtractor()

    @staticmethod
    def compute_psnr(x: torch.Tensor, x_hat: torch.Tensor) -> float:
        """Peak Signal-to-Noise Ratio (dB) on range [0, 1]."""
        mse = F.mse_loss(x, x_hat).item()
        if mse == 0:
            return 100.0
        return 10.0 * math.log10(1.0 / mse)

    @staticmethod
    def compute_ssim(x: torch.Tensor, x_hat: torch.Tensor) -> float:
        """Mean Structural Similarity Index Measure (SSIM)."""
        with torch.no_grad():
            val = torch_ssim(x, x_hat).item()
        return float(val)

    def compute_lpips(self, x: torch.Tensor, x_hat: torch.Tensor) -> float:
        """
        Learned Perceptual Image Patch Similarity (LPIPS) surrogate.
        Lower is better (0 = identical).
        """
        with torch.no_grad():
            fx = self.feat_extractor(x)
            fh = self.feat_extractor(x_hat)
            diffs = []
            for f1, f2 in zip(fx, fh):
                diffs.append(F.l1_loss(f1, f2).item())
            lpips = float(np.mean(diffs))
        return lpips

    def compute_energy_joules(self, num_symbols: int, snr_db: float) -> float:
        """
        Total energy consumed per image:
        E = P_tx * (N_symbols / (B * log2(1 + SNR))) + P_circuit * T_proc
        """
        snr_linear = 10.0 ** (snr_db / 10.0)
        shannon_cap = self.bandwidth * math.log2(1.0 + snr_linear)
        tx_duration = num_symbols / max(shannon_cap, 1e-4)

        e_tx = self.tx_power * tx_duration
        e_circuit = self.circuit_power * self.proc_time
        return e_tx + e_circuit

    def compute_energy_efficiency(self, ssim_val: float, energy_joules: float) -> float:
        """Energy efficiency: eta = SSIM / Joules."""
        return ssim_val / max(energy_joules, 1e-8)

    def evaluate_batch(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        num_symbols: int,
        snr_db: float,
        bits_per_symbol: int = 16
    ) -> dict:
        """
        Complete metrics dictionary for a batch.
        """
        psnr_val = self.compute_psnr(x, x_hat)
        ssim_val = self.compute_ssim(x, x_hat)
        lpips_val = self.compute_lpips(x, x_hat)
        energy_j = self.compute_energy_joules(num_symbols, snr_db)
        ee_val = self.compute_energy_efficiency(ssim_val, energy_j)
        total_bits = num_symbols * bits_per_symbol

        return {
            "psnr": psnr_val,
            "ssim": ssim_val,
            "lpips": lpips_val,
            "energy_joules": energy_j,
            "energy_efficiency": ee_val,
            "num_symbols": num_symbols,
            "total_bits": total_bits
        }
