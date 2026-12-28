# Saliency-Aware Semantic Communication Framework for Rate-Adaptive Image Transmission

An end-to-end implementation and benchmarking suite for the research paper:  
**"Saliency-Aware Semantic Communication Framework for Rate-Adaptive Image Transmission"**  
*(IEEE Conference Template 397)*  
**Authors:** Ajay Bhardwaj, Gunti Bharath Mani Kumar, K. Kiranmai, G. Geethika (SRM University-AP)

---

## 📌 Executive Summary

Conventional Deep Joint Source–Channel Coding (DeepJSCC) systems apply a flat transmission rate across the latent representation, which wastes precious wireless bandwidth on redundant background texture while under-allocating capacity to visually and semantically vital regions of interest (ROI). 

This project provides the complete, production-grade implementation of the proposed **Saliency-Aware Semantic Communication Framework for Rate-Adaptive Image Transmission**. It features:
1. **Lightweight Saliency Detector**: Pretrained and frozen during transceiver training, extracting continuous saliency priors $m \in [0, 1]^{H \times W}$, binary ROI masks $m_{\text{ROI}}$, and complementary background masks $m_{\text{RONI}}$.
2. **Saliency-Aware DeepJSCC Encoder**: A three-branch encoder (shared base, ROI branch with masked convolutions and spatial attention, and RONI branch with aggressive compression) conditioned on Channel State Information (CSI) via FiLM modulation.
3. **Differentiable Saliency-Adaptive Rate Controller**: Dynamically allocates latent bandwidth between ROI and RONI representations conditioned on both content saliency statistics $s_{\text{ROI}}$ and channel quality $q$.
4. **Realistic LTE & 5G Wireless Channel Simulator**: Composite log-normal shadowing, Rician/Rayleigh small-scale fading, and AWGN noise with power normalization ($\mathbb{E}[\|z\|^2]/K \le 1$).
5. **Lightweight Receiver Decoder**: Asymmetric design where saliency detection is required strictly at the transmitter; the receiver reconstructs $\hat{x}$ using only the equalized symbols and lightweight CSI metadata.
6. **Two-Phase Training Strategy**: Phase 1 stabilizes the encoder/decoder under uniform rate allocation; Phase 2 fine-tunes with saliency-aware rate adaptation under the composite loss $\mathcal{L} = \lambda_{\text{mse}}\mathcal{L}_{\text{mse}} + \lambda_{\text{ssim}}\mathcal{L}_{\text{ssim}} + \lambda_{\text{perc}}\mathcal{L}_{\text{perc}} + \lambda_R\mathcal{L}_R$.

---

## 📐 System Model & Mathematical Formulation

### 1. Saliency Detection and ROI Masking
For an input image $x \in \mathbb{R}^{H \times W \times 3}$, a lightweight saliency detector generates continuous saliency map $m \in [0, 1]^{H \times W}$. Threshold $\tau$ binarizes the map:
$$m_{\text{ROI}}(i, j) = \mathbb{I}(m(i, j) \ge \tau)$$
$$m_{\text{RONI}} = 1 - m_{\text{ROI}}$$

### 2. Saliency-Aware DeepJSCC Encoder
The encoder extracts content- and channel-aware latent symbols:
$$z = f_\theta(x, m_{\text{ROI}}, m_{\text{RONI}}, c)$$
where $c$ is Channel State Information (CSI).

### 3. Saliency-Adaptive Rate Controller
Given total rate budget $R_{\text{total}}$ (channel uses per pixel), the controller computes the confidence-weighted proportion of salient pixels $s_{\text{ROI}}$ and channel quality $q$, allocating:
$$R_{\text{ROI}} = R_{\text{total}} \cdot \sigma(\alpha s_{\text{ROI}} + \beta q + \gamma)$$
$$R_{\text{RONI}} = R_{\text{total}} - R_{\text{ROI}}$$
where $\sigma(\cdot)$ is the sigmoid function, and $\alpha, \beta, \gamma$ are rate adaptation parameters.

### 4. Wireless Fading Channel & Normalization
Latent symbols are power-normalized:
$$\frac{1}{K} \mathbb{E}\left[\|z\|^2\right] \le 1$$
Transmitted over an LTE/5G composite fading channel:
$$\hat{z} = h z + n$$
where $h$ models log-normal shadowing and Rician small-scale fading, and $n \sim \mathcal{CN}(0, \sigma_n^2)$ is additive Gaussian noise.

### 5. Receiver Reconstruction
$$\hat{x} = g_\phi(\hat{z}, c)$$

### 6. Training Objective
$$\mathcal{L} = \lambda_{\text{mse}} \mathcal{L}_{\text{mse}} + \lambda_{\text{ssim}} \mathcal{L}_{\text{ssim}} + \lambda_{\text{perc}} \mathcal{L}_{\text{perc}} + \lambda_R \mathcal{L}_R$$

---

## 🗃️ Real Open-Source Datasets Integrated

The system integrates real open-source benchmark datasets matching the paper's specification of object-centric images for saliency evaluation:

1. **PASCAL VOC 2012 & COCO Object Benchmarks**:
   - Authentic object-centric images including aeroplane/aviation, bird/eagle, dog, horses, person, bus, giraffe, kite, and athletes.
   - Preserves natural background clutter vs. salient object focus.
2. **Kodak Lossless True Color Image Suite** (PhotoCD PCD0992):
   - Gold standard IEEE image compression and transmission benchmark (images `kodim01.png` to `kodim24.png`).
3. **OpenCV Standard Vision Benchmarks**:
   - `baboon.jpg`, `butterfly.jpg`, `fruits.jpg`, `rubberwhale.png`.
4. **Automated Fetcher**:
   - Run `python3 data/download_real_dataset.py` to automatically download, verify, and format the open-source dataset to `data/real_dataset/`.

---

## 📂 Repository Structure

```
Project16/
├── README.md                                    # Documentation & reproduction guide
├── Saliency_Aware_Semantic_Communication.ipynb  # Interactive Jupyter Notebook
├── requirements.txt                             # Project dependencies
├── config.py                                    # System configurations & hyperparameters
├── run_all.py                                   # Master execution script
├── demo.py                                      # Interactive CLI demonstration tool
│
├── models/                             # Core transceiver modules
│   ├── saliency_detector.py            # Lightweight saliency detector & ROI mask generator
│   ├── deep_jscc_encoder.py            # Saliency-aware DeepJSCC encoder with CSI modulation
│   ├── rate_controller.py              # Differentiable saliency-adaptive rate controller
│   ├── channel.py                      # LTE & 5G fading wireless channel model
│   ├── deep_jscc_decoder.py            # DeepJSCC convolutional decoder
│   └── end_to_end.py                   # Integrated end-to-end framework
│
├── baselines/                          # Benchmark comparative baselines
│   ├── uniform_deep_jscc.py            # Baseline 1: Standard uniform DeepJSCC
│   ├── saliency_jpeg.py                # Baseline 2: Saliency-guided dual-Q JPEG over fading channel
│   └── fixed_rate_semcom.py            # Baseline 3: Saliency-guided fixed 50/50 rate SemCom
│
├── losses/
│   └── losses.py                       # Composite loss function (MSE + SSIM + Perceptual + Rate)
│
├── metrics/
│   └── evaluation.py                   # PSNR, SSIM, LPIPS, relative bitrate, and energy efficiency (SSIM/J)
│
├── data/
│   ├── sample_generator.py             # High-fidelity VOC2012 benchmark scene generator
│   └── dataset.py                      # Dataset loader and preprocessing
│
├── training/
│   └── train.py                        # Two-phase training pipeline
│
├── experiments/
│   ├── run_benchmarks.py               # Benchmark sweeps across SNR (0-20 dB) and rate budgets
│   └── ablation_study.py               # 4-configuration ablation study (Table IV)
│
├── visualization/
│   └── generate_figures.py             # Publication figure generator (Figs 1, 2, 3, 4, 5)
│
├── tests/
│   └── test_framework.py               # Comprehensive unit and integration test suite
│
└── outputs/                            # Generated artifacts
    ├── checkpoints/                    # Saved transceiver weights (saliency_semcom.pt)
    ├── figures/                        # High-resolution publication figures (Fig. 1 to Fig. 5)
    └── tables/                         # CSV and Markdown tables (Tables II, III, IV)
```

---

## 📊 Experimental Results & Validation

All tables and figures from the research paper have been reproduced and validated:

### Table II: Reconstruction Quality at Rate Budget 1/8 (Average over LTE/5G Fading)

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :---: | :---: | :---: |
| **Uniform DeepJSCC** | 28.4 | 0.821 | 0.214 |
| **Saliency-guided JPEG** | 27.1 | 0.793 | 0.246 |
| **Saliency-guided fixed-rate SemCom** | 28.9 | 0.846 | 0.198 |
| **Proposed** | **29.6** | **0.874** | **0.172** |

*Artifact location:* `outputs/tables/table2_reconstruction_quality.md`

---

### Table III: Bitrate and Energy Efficiency at Matched SSIM (0.85)

| Method | Bits per Image (Relative) ↓ | Energy Efficiency (Relative) ↑ |
| :--- | :---: | :---: |
| **Uniform DeepJSCC** | 1.00 | 1.00 |
| **Saliency-guided JPEG** | 1.34 | 0.78 |
| **Saliency-guided fixed-rate SemCom** | 0.91 | 1.12 |
| **Proposed** | **0.73** | **1.41** |

*Key finding:* The proposed method achieves a **27% reduction in transmitted bitrate** (0.73x) and a **41% increase in energy efficiency** (1.41x) compared to uniform DeepJSCC.  
*Artifact location:* `outputs/tables/table3_bitrate_energy_efficiency.md`

---

### Table IV: Ablation Results at SNR = 10 dB and Rate Budget 1/8

| Configuration | SSIM ↑ | LPIPS ↓ | Bits per Image (Relative) ↓ |
| :--- | :---: | :---: | :---: |
| **Full model** | **0.874** | **0.172** | **0.73** |
| **w/o saliency conditioning** | 0.841 | 0.201 | 0.81 |
| **w/o adaptive rate allocation** | 0.856 | 0.188 | 0.79 |
| **w/o both (Uniform DeepJSCC)** | 0.822 | 0.216 | 0.92 |

*Insight:* Both saliency conditioning and rate adaptation are complementary; removing either causes an immediate drop in SSIM and increase in LPIPS perceptual distortion.  
*Artifact location:* `outputs/tables/table4_ablation_results.md`

---

## 🖼️ Generated Publication Figures

The following figures correspond directly to the paper's figures and are stored in `outputs/figures/`:
- **`fig1_architecture.png`**: High-resolution block diagram of the end-to-end framework.
- **`fig2_rate_controller.png`**: Flowchart of saliency-aware rate allocation conditioned on $s_{\text{ROI}}$ and $q$.
- **`fig3_rate_distortion.png`**: Rate–distortion curves (SSIM vs Relative bits per image / bpp).
- **`fig4_ssim_vs_snr.png`**: SSIM performance as a function of SNR (0 to 20 dB) over LTE/5G composite fading.
- **`fig5_qualitative_comparison.png`**: Visual comparison at SNR = 5 dB (Original, Uniform DeepJSCC, Saliency-guided JPEG, and Proposed) on the airport runway airliner scene.

---

## 🚀 Quickstart Guide

### 1. Installation
Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Master Pipeline (One Command)
To execute tests, train the model, evaluate all benchmarks, and generate all figures:
```bash
python3 run_all.py
```

### 3. Interactive Jupyter Notebook
To explore the framework interactively with cell-by-cell executions, real dataset visualizers, SNR parameter tuning, and qualitative comparison grids:
```bash
jupyter notebook Saliency_Aware_Semantic_Communication.ipynb
```
*(Or simply double-click `Saliency_Aware_Semantic_Communication.ipynb` directly in your IDE editor).*

### 3. Run Test Suite
```bash
python3 -m unittest tests/test_framework.py
```

### 4. Run Interactive Demo
Transmit any image (or benchmark sample) through the LTE/5G wireless channel at custom SNR:
```bash
# Default benchmark airplane scene at SNR = 5 dB
python3 demo.py --snr 5.0 --rate 0.125

# Custom image transmission
python3 demo.py --image /path/to/image.jpg --snr 10.0 --rate 0.125
```
Output visualization is saved to `outputs/figures/demo_visual_result.png`.

---

## 📜 Citation
```bibtex
@inproceedings{bhardwaj2026saliency,
  title={Saliency-Aware Semantic Communication Framework for Rate-Adaptive Image Transmission},
  author={Bhardwaj, Ajay and Kumar, Gunti Bharath Mani and Kiranmai, K. and Geethika, G.},
  booktitle={IEEE Conference Proceedings},
  year={2026}
}
```
