from __future__ import annotations

import torch
import torch.nn.functional as F


def jepa_loss(output: dict[str, torch.Tensor], progress_true: torch.Tensor, alpha: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    latent_loss = F.mse_loss(output["z_hat"], output["z_target"].detach())
    progress_loss = F.mse_loss(output["progress"], progress_true)
    total = latent_loss + alpha * progress_loss
    return total, {
        "latent_loss": float(latent_loss.item()),
        "progress_loss": float(progress_loss.item()),
        "total_loss": float(total.item()),
    }

