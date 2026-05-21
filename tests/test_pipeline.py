from __future__ import annotations

import torch

from dreamjepa.candidates import GaussianCandidateGenerator
from dreamjepa.data import ChunkDataset, build_chunk_arrays, generate_episodes
from dreamjepa.losses import jepa_loss
from dreamjepa.models import JEPAWorldModel, MLPChunkPolicy
from dreamjepa.reranker import JEPAReranker


def test_dataset_shapes() -> None:
    arrays = build_chunk_arrays(generate_episodes(3, seed=5, max_steps=12), chunk_len=3)
    dataset = ChunkDataset(arrays)
    sample = dataset[0]
    assert sample["state"].shape == (8,)
    assert sample["action_chunk"].shape == (3, 2)
    assert sample["next_state"].shape == (8,)


def test_jepa_forward_and_loss() -> None:
    model = JEPAWorldModel(chunk_len=3, latent_dim=16)
    state = torch.zeros(4, 8)
    chunk = torch.zeros(4, 3, 2)
    output = model(state, chunk, state)
    loss, stats = jepa_loss(output, torch.zeros(4))
    assert output["z_hat"].shape == (4, 16)
    assert loss.item() >= 0.0
    assert "latent_loss" in stats


def test_policy_and_reranker() -> None:
    policy = MLPChunkPolicy(chunk_len=3)
    world_model = JEPAWorldModel(chunk_len=3)
    generator = GaussianCandidateGenerator(num_candidates=4)
    reranker = JEPAReranker(world_model, generator)
    base = policy(torch.zeros(1, 8))[0]
    selected, details = reranker.select(torch.zeros(8), base)
    assert selected.shape == (3, 2)
    assert details["scores"].shape == (4,)

