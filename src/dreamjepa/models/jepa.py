from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn


class StateEncoder(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(state), dim=-1)


class ActionConditionedPredictor(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, chunk_len: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim * chunk_len, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, latent: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        action_flat = action_chunk.flatten(start_dim=-2) if action_chunk.ndim == 3 else action_chunk
        x = torch.cat([latent, action_flat], dim=-1)
        return F.normalize(self.net(x), dim=-1)


class JEPAWorldModel(nn.Module):
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 2,
        chunk_len: int = 4,
        latent_dim: int = 48,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.latent_dim = latent_dim
        self.encoder = StateEncoder(state_dim, latent_dim, hidden_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.predictor = ActionConditionedPredictor(latent_dim, action_dim, chunk_len, hidden_dim)
        self.progress_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
        next_state: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_t = self.encoder(state)
        z_hat = self.predictor(z_t, action_chunk)
        progress = torch.sigmoid(self.progress_head(z_hat)).squeeze(-1)
        output = {"z_t": z_t, "z_hat": z_hat, "progress": progress}
        if next_state is not None:
            with torch.no_grad():
                output["z_target"] = self.target_encoder(next_state)
        return output

    @torch.no_grad()
    def update_target_encoder(self, tau: float = 0.99) -> None:
        for target_param, online_param in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target_param.data.mul_(tau).add_(online_param.data, alpha=1.0 - tau)

