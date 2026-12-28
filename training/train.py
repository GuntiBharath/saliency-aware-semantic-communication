"""
Two-Phase Training Pipeline for Saliency-Aware SemCom Transceiver.
Paper reference: Section III-E:
"Training is done in two phases: the first is to stabilize the encoder by training with uniform
rate allocation, and the second is to train with saliency-aware rate adaptation."
"""

import os
import torch
import torch.optim as optim
from models.end_to_end import SaliencyAwareSemCom
from losses.losses import JointSemComLoss
from data.dataset import get_dataloader
from config import CHECKPOINTS_DIR, DATA_DIR


def train_transceiver(
    data_dir: str = DATA_DIR,
    num_epochs_phase1: int = 5,
    num_epochs_phase2: int = 5,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    save_path: str = os.path.join(CHECKPOINTS_DIR, "saliency_semcom.pt"),
    device: str = "cpu"
):
    print("=" * 60)
    print("Starting Saliency-Aware Semantic Communication Transceiver Training")
    print(f"Device: {device} | Phase 1 Epochs: {num_epochs_phase1} | Phase 2 Epochs: {num_epochs_phase2}")
    print("=" * 60)

    loader = get_dataloader(data_dir=data_dir, batch_size=batch_size, is_train=True)

    # Initialize model
    model = SaliencyAwareSemCom().to(device)
    criterion = JointSemComLoss().to(device)

    # ========================================================
    # PHASE 1: Stabilize encoder with uniform rate allocation
    # ========================================================
    print("\n--- PHASE 1: Stabilizing Encoder with Uniform Rate Allocation ---")
    model.train()
    # Freeze rate controller in phase 1
    for param in model.rate_controller.parameters():
        param.requires_grad = False

    optimizer_p1 = optim.Adam([
        {'params': model.encoder.parameters()},
        {'params': model.decoder.parameters()}
    ], lr=learning_rate)

    for epoch in range(1, num_epochs_phase1 + 1):
        total_epoch_loss = 0.0
        total_ssim = 0.0
        batches = 0

        for images, _ in loader:
            images = images.to(device)
            optimizer_p1.zero_grad()

            # Train with uniform 50/50 allocation in Phase 1
            outputs = model(images, snr_db=10.0, use_adaptive_rate=False, use_saliency_cond=True)
            loss, metrics = criterion(images, outputs["x_hat"], outputs["rho_roi"])

            loss.backward()
            optimizer_p1.step()

            total_epoch_loss += metrics["loss_total"]
            total_ssim += metrics["ssim"]
            batches += 1

        avg_loss = total_epoch_loss / max(batches, 1)
        avg_ssim = total_ssim / max(batches, 1)
        print(f"Phase 1 - Epoch [{epoch}/{num_epochs_phase1}] Loss: {avg_loss:.4f} | SSIM: {avg_ssim:.4f}")

    # ========================================================
    # PHASE 2: Train with Saliency-Aware Rate Adaptation
    # ========================================================
    print("\n--- PHASE 2: Saliency-Aware Rate Adaptation Fine-Tuning ---")
    # Unfreeze rate controller
    for param in model.rate_controller.parameters():
        param.requires_grad = True

    optimizer_p2 = optim.Adam(model.parameters(), lr=learning_rate * 0.5)

    for epoch in range(1, num_epochs_phase2 + 1):
        total_epoch_loss = 0.0
        total_ssim = 0.0
        batches = 0

        for images, _ in loader:
            images = images.to(device)
            optimizer_p2.zero_grad()

            # Randomize SNR during Phase 2 for robust wireless channel adaptation
            snr_sample = float(torch.empty(1).uniform_(0.0, 20.0).item())

            # Full saliency-conditioned and rate-adaptive pipeline
            outputs = model(images, snr_db=snr_sample, use_adaptive_rate=True, use_saliency_cond=True)
            loss, metrics = criterion(images, outputs["x_hat"], outputs["rho_roi"], outputs["m_roi"])

            loss.backward()
            optimizer_p2.step()

            total_epoch_loss += metrics["loss_total"]
            total_ssim += metrics["ssim"]
            batches += 1

        avg_loss = total_epoch_loss / max(batches, 1)
        avg_ssim = total_ssim / max(batches, 1)
        print(f"Phase 2 - Epoch [{epoch}/{num_epochs_phase2}] Loss: {avg_loss:.4f} | SSIM: {avg_ssim:.4f}")

    # Save trained checkpoint
    torch.save({
        'model_state_dict': model.state_dict(),
        'alpha': model.rate_controller.alpha.item(),
        'beta': model.rate_controller.beta.item(),
        'gamma': model.rate_controller.gamma.item()
    }, save_path)
    print(f"\nModel checkpoint successfully saved to {save_path}")
    return model


if __name__ == "__main__":
    train_transceiver(num_epochs_phase1=2, num_epochs_phase2=2)
