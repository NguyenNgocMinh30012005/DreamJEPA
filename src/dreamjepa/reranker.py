from __future__ import annotations

import torch

from dreamjepa.candidates import GaussianCandidateGenerator
from dreamjepa.models.jepa import JEPAWorldModel


class JEPAReranker:
    def __init__(
        self,
        world_model: JEPAWorldModel,
        candidate_generator: GaussianCandidateGenerator,
        device: str = "cpu",
    ) -> None:
        self.world_model = world_model.to(device)
        self.candidate_generator = candidate_generator
        self.device = device

    @torch.no_grad()
    def select(self, state: torch.Tensor, base_action_chunk: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.world_model.eval()
        candidates = self.candidate_generator.generate(base_action_chunk.detach().cpu())
        state_batch = state.detach().cpu().unsqueeze(0).repeat(candidates.shape[0], 1).to(self.device)
        output = self.world_model(state_batch, candidates.to(self.device))
        scores = output["progress"]
        best_idx = int(torch.argmax(scores).item())
        return candidates[best_idx].detach().cpu(), {
            "scores": scores.detach().cpu(),
            "progress": output["progress"].detach().cpu(),
        }

