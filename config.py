"""
Configuration settings for Saliency-Aware Semantic Communication Framework
for Rate-Adaptive Image Transmission (IEEE Conference Template 397).
"""

import os
from dataclasses import dataclass, field
from typing import List, Tuple

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
DATA_DIR = os.path.join(BASE_DIR, "data", "real_dataset")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


@dataclass
class SaliencyConfig:
    threshold_tau: float = 0.5
    backbone: str = "lightweight_mobilenet"
    feature_channels: int = 64
    blur_kernel_size: int = 5


@dataclass
class ChannelConfig:
    channel_type: str = "lte_5g_fading"  # Options: 'awgn', 'rayleigh', 'rician', 'lte_5g_fading'
    rician_k_factor_db: float = 4.0      # Rician small-scale fading K-factor (dB)
    shadowing_std_db: float = 4.0        # Log-normal shadowing std dev (dB)
    snr_db_range: Tuple[float, float] = (0.0, 20.0)
    eval_snrs: List[float] = field(default_factory=lambda: [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0])


@dataclass
class RateControllerConfig:
    rate_budgets: List[float] = field(default_factory=lambda: [1/16, 1/8, 1/4, 1/2])
    default_rate_budget: float = 1/8     # 1/8 channel uses per pixel
    alpha: float = 2.4                   # Weight for saliency score s_ROI
    beta: float = 1.2                    # Weight for channel quality score q
    gamma: float = -1.5                  # Bias parameter for rate controller sigmoid
    min_roi_rate_frac: float = 0.2
    max_roi_rate_frac: float = 0.85


@dataclass
class ModelConfig:
    image_size: int = 256
    in_channels: int = 3
    base_channels: int = 64
    latent_channels: int = 64
    downsample_factor: int = 8           # 256 / 8 = 32x32 latent grid
    csi_dim: int = 4                     # [normalized_snr, channel_gain_real, channel_gain_imag, noise_std]


@dataclass
class LossWeights:
    lambda_mse: float = 1.0
    lambda_ssim: float = 0.5
    lambda_perc: float = 0.1
    lambda_r: float = 0.05


@dataclass
class EnergyModelConfig:
    tx_power_watt: float = 0.2           # 200 mW transmit power
    bandwidth_hz: float = 10e6           # 10 MHz channel bandwidth
    circuit_power_watt: float = 0.1      # 100 mW baseband / circuit power
    proc_time_per_image_sec: float = 0.015


@dataclass
class ExperimentConfig:
    saliency: SaliencyConfig = field(default_factory=SaliencyConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    rate: RateControllerConfig = field(default_factory=RateControllerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossWeights = field(default_factory=LossWeights)
    energy: EnergyModelConfig = field(default_factory=EnergyModelConfig)
    seed: int = 42
    batch_size: int = 4
    num_epochs_phase1: int = 5
    num_epochs_phase2: int = 5
    learning_rate: float = 1e-4
