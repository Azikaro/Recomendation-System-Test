"""Training entry point for the movie recommender model."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import create_dataloader, load_dataset, samples_to_model_inputs
from src.model import MovieRecommenderModel, build_model
from src.utils import load_json, save_json


def parse_args() -> argparse.Namespace:
    """Parse training command line arguments."""
    parser = argparse.ArgumentParser(description="Train the movie recommender model.")
    parser.add_argument("--config", default="configs/config.json", help="Path to config JSON.")
    parser.add_argument("--movies", default="data/movies.csv", help="Path to movies.csv.")
    parser.add_argument("--mappings", default="data/mappings.json", help="Path to mappings.json.")
    parser.add_argument(
        "--train-ratings",
        default="data/train_ratings.csv",
        help="Path to train_ratings.csv.",
    )
    parser.add_argument(
        "--val-ratings",
        default="data/val_ratings.csv",
        help="Path to val_ratings.csv.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Training device.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for config epochs.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Optional override for checkpoint directory.",
    )
    parser.add_argument(
        "--final-model-dir",
        default=None,
        help="Optional override for final model directory.",
    )
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=None,
        help="Optional debug limit for train batches per epoch.",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=None,
        help="Optional debug limit for validation batches.",
    )
    return parser.parse_args()


def select_device(device_name: str) -> torch.device:
    """Return the torch device used for training."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return torch.device(device_name)


def move_batch_to_device(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    """Move every tensor in a batch to the selected device."""
    return {key: value.to(device) for key, value in batch.items()}


def run_train_epoch(
    model: MovieRecommenderModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    total_examples = 0
    correct = 0

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        batch = move_batch_to_device(batch, device)
        targets = batch["target"]

        optimizer.zero_grad(set_to_none=True)
        logits = model(**samples_to_model_inputs(batch))
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        correct += count_correct_predictions(logits.detach(), targets)

    return summarize_epoch(total_loss, total_examples, correct)


@torch.no_grad()
def run_eval_epoch(
    model: MovieRecommenderModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run one validation epoch."""
    model.eval()
    total_loss = 0.0
    total_examples = 0
    correct = 0

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        batch = move_batch_to_device(batch, device)
        targets = batch["target"]
        logits = model(**samples_to_model_inputs(batch))
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        correct += count_correct_predictions(logits, targets)

    return summarize_epoch(total_loss, total_examples, correct)


def count_correct_predictions(logits: Tensor, targets: Tensor) -> int:
    """Count predictions where sigmoid(logit) crosses the 0.5 threshold correctly."""
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    return int((predictions == targets).sum().item())


def summarize_epoch(total_loss: float, total_examples: int, correct: int) -> Dict[str, float]:
    """Build metric dictionary for an epoch."""
    if total_examples == 0:
        return {"loss": 0.0, "accuracy": 0.0}
    return {
        "loss": total_loss / total_examples,
        "accuracy": correct / total_examples,
    }


def save_model_safetensors(model: MovieRecommenderModel, path: Path) -> None:
    """Save model state dict in the safetensors file format."""
    save_safetensors(model.state_dict(), path)


def save_safetensors(state_dict: Dict[str, Tensor], path: Path) -> None:
    """Write tensors using the safetensors binary layout.

    This keeps the training script usable even when the optional ``safetensors``
    package is not installed in the local Python environment.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, object] = {
        "__metadata__": {
            "format": "pt",
        }
    }
    tensor_bytes = []
    offset = 0

    for name, tensor in state_dict.items():
        tensor = tensor.detach().cpu().contiguous()
        dtype = safetensors_dtype(tensor)
        data = tensor.numpy().tobytes(order="C")
        end_offset = offset + len(data)

        header[name] = {
            "dtype": dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, end_offset],
        }
        tensor_bytes.append(data)
        offset = end_offset

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")

    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(header_bytes)))
        file.write(header_bytes)
        for data in tensor_bytes:
            file.write(data)


def safetensors_dtype(tensor: Tensor) -> str:
    """Map a torch dtype to a safetensors dtype name."""
    dtype_map = {
        torch.float64: "F64",
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    try:
        return dtype_map[tensor.dtype]
    except KeyError as exc:
        raise TypeError(f"Unsupported dtype for safetensors: {tensor.dtype}") from exc


def save_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    model: MovieRecommenderModel,
    optimizer: torch.optim.Optimizer,
    config: Dict[str, object],
    train_metrics: Dict[str, float],
    val_metrics: Optional[Dict[str, float]],
) -> Path:
    """Save an epoch checkpoint."""
    checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    save_model_safetensors(model, checkpoint_path / "model.safetensors")
    torch.save(optimizer.state_dict(), checkpoint_path / "optimizer.pt")
    save_json(config, checkpoint_path / "config.json")
    save_json(
        {
            "epoch": epoch,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        checkpoint_path / "trainer_state.json",
    )

    return checkpoint_path


def save_final_model(
    final_model_dir: Path,
    model: MovieRecommenderModel,
    config: Dict[str, object],
    metrics_history: Dict[str, object],
    mappings_path: Path,
) -> None:
    """Save final model weights and metadata."""
    final_model_dir.mkdir(parents=True, exist_ok=True)
    save_model_safetensors(model, final_model_dir / "model.safetensors")
    save_json(config, final_model_dir / "config.json")
    save_json(metrics_history, final_model_dir / "metrics.json")

    if mappings_path.exists():
        shutil.copy2(mappings_path, final_model_dir / "mappings.json")


def train(args: argparse.Namespace) -> None:
    """Run the full training pipeline."""
    config_path = Path(args.config)
    config = load_json(config_path)
    device = select_device(args.device)

    print(f"Device: {device}")
    print("Loading datasets...")

    train_dataset = load_dataset(
        args.train_ratings,
        movies_path=args.movies,
        config=config,
    )
    val_dataset = load_dataset(
        args.val_ratings,
        movies_path=args.movies,
        seed_ratings_path=args.train_ratings,
        config=config,
    )

    train_loader = create_dataloader(
        train_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = create_dataloader(
        val_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=args.num_workers,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    model = build_model(config).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=float(config["learning_rate"]))

    checkpoint_dir = Path(args.checkpoint_dir or str(config["checkpoint_dir"]))
    final_model_dir = Path(args.final_model_dir or str(config["final_model_dir"]))
    epochs = int(args.epochs or config["epochs"])
    history = {"epochs": []}

    for epoch in range(1, epochs + 1):
        train_metrics = run_train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            max_batches=args.limit_train_batches,
        )
        val_metrics = run_eval_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            max_batches=args.limit_val_batches,
        )

        checkpoint_path = save_checkpoint(
            checkpoint_dir=checkpoint_dir,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            config=config,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )

        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "checkpoint": str(checkpoint_path),
        }
        history["epochs"].append(epoch_record)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

    save_final_model(
        final_model_dir=final_model_dir,
        model=model,
        config=config,
        metrics_history=history,
        mappings_path=Path(args.mappings),
    )
    print(f"Final model saved to: {final_model_dir}")


def main() -> None:
    """Run model training."""
    train(parse_args())


if __name__ == "__main__":
    main()
