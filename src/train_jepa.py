from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from dreamjepa.config import merge_config
from dreamjepa.data import ChunkDataset, ensure_dataset
from dreamjepa.losses import jepa_loss
from dreamjepa.models import JEPAWorldModel
from dreamjepa.utils import seed_everything
from dreamjepa.utils.checkpoint import save_checkpoint


def train(config: dict) -> dict[str, float]:
    seed_everything(int(config["seed"]))
    device = "cuda" if torch.cuda.is_available() and config.get("device") == "cuda" else "cpu"
    arrays = ensure_dataset(
        config.get("dataset", "data/offline_chunks.npz"),
        episodes=int(config["episodes"]),
        chunk_len=int(config["chunk_len"]),
        seed=int(config["seed"]),
    )
    dataset = ChunkDataset(arrays)
    train_size = max(1, int(len(dataset) * 0.9))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(config["seed"]))
    loader = DataLoader(train_ds, batch_size=int(config["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(config["batch_size"])) if val_size else []
    model = JEPAWorldModel(
        chunk_len=int(config["chunk_len"]),
        latent_dim=int(config["latent_dim"]),
        hidden_dim=int(config["hidden_dim"]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    tau = float(config["target_tau"])
    last = {"total_loss": 0.0, "latent_loss": 0.0, "progress_loss": 0.0}
    for _ in range(int(config["epochs"])):
        model.train()
        for batch in loader:
            output = model(batch["state"].to(device), batch["action_chunk"].to(device), batch["next_state"].to(device))
            loss, stats = jepa_loss(output, batch["progress"].to(device), alpha=float(config["alpha_progress"]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.update_target_encoder(tau=tau)
            last = stats
    val_loss = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            output = model(batch["state"].to(device), batch["action_chunk"].to(device), batch["next_state"].to(device))
            loss, _ = jepa_loss(output, batch["progress"].to(device), alpha=float(config["alpha_progress"]))
            val_loss += float(loss.item())
            count += 1
    save_checkpoint(
        Path(config["output"]),
        {
            "model": model.state_dict(),
            "config": {
                "chunk_len": int(config["chunk_len"]),
                "hidden_dim": int(config["hidden_dim"]),
                "latent_dim": int(config["latent_dim"]),
                "state_dim": 8,
                "action_dim": 2,
            },
            "train_loss": last,
            "val_loss": val_loss / max(count, 1),
        },
    )
    return {**last, "val_loss": val_loss / max(count, 1), "num_samples": float(len(dataset))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jepa_world_model.yaml")
    parser.add_argument("--output", default="experiments/jepa.pt")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {"output": args.output, "dataset": args.dataset}
    if args.quick:
        overrides.update({"episodes": 40, "epochs": 4, "batch_size": 64})
    print(train(merge_config(args.config, overrides)))


if __name__ == "__main__":
    main()

