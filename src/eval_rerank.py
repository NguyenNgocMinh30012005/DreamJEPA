from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dreamjepa.candidates import GaussianCandidateGenerator
from dreamjepa.models import JEPAWorldModel, MLPChunkPolicy
from dreamjepa.reranker import JEPAReranker
from dreamjepa.utils.checkpoint import load_checkpoint
from dreamjepa.utils.metrics import evaluate_controller, policy_action
from dreamjepa.utils.visualization import save_gif


def load_policy(path: str, device: str) -> MLPChunkPolicy:
    checkpoint = load_checkpoint(path, map_location=device)
    config = checkpoint["config"]
    model = MLPChunkPolicy(chunk_len=config["chunk_len"], hidden_dim=config["hidden_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def load_jepa(path: str, device: str) -> JEPAWorldModel:
    checkpoint = load_checkpoint(path, map_location=device)
    config = checkpoint["config"]
    model = JEPAWorldModel(
        chunk_len=config["chunk_len"],
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.no_grad()
def policy_chunk(policy: MLPChunkPolicy, state, device: str) -> torch.Tensor:
    state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
    return policy(state_tensor)[0].detach().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="experiments/policy.pt")
    parser.add_argument("--jepa", default="experiments/jepa.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--candidate-sigma", type=float, default=0.18)
    parser.add_argument("--output", default="results/tables/jepa_rerank_metrics.json")
    parser.add_argument("--make-gif", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(args.policy, device=device)
    jepa = load_jepa(args.jepa, device=device)
    reranker = JEPAReranker(jepa, GaussianCandidateGenerator(args.num_candidates, args.candidate_sigma), device=device)

    baseline = evaluate_controller(lambda state: policy_action(policy, state, device=device), args.episodes, args.seed)

    def reranked_action(state):
        base = policy_chunk(policy, state, device)
        selected, _ = reranker.select(torch.from_numpy(state).float(), base)
        return selected[0].numpy()

    reranked = evaluate_controller(reranked_action, args.episodes, args.seed, capture_episode=args.make_gif)
    frames = reranked.pop("frames", None)
    metrics = {"baseline": baseline, "jepa_rerank": reranked}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.make_gif and frames:
        save_gif(frames, "results/videos/dreamjepa_rerank.gif")
    print(metrics)


if __name__ == "__main__":
    main()

