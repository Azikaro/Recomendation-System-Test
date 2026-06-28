"""Evaluation entry point for validation and test splits."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import create_dataloader, load_dataset, samples_to_model_inputs
from src.model import MovieRecommenderModel, build_model
from src.train import count_correct_predictions, select_device
from src.utils import load_json, save_json


Prediction = Tuple[int, float, float]


def parse_args() -> argparse.Namespace:
    """Parse evaluation command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate the movie recommender model.")
    parser.add_argument("--config", default="models/final_model/config.json")
    parser.add_argument("--weights", default="models/final_model/model.safetensors")
    parser.add_argument("--movies", default="data/movies.csv")
    parser.add_argument("--train-ratings", default="data/train_ratings.csv")
    parser.add_argument("--val-ratings", default="data/val_ratings.csv")
    parser.add_argument("--test-ratings", default="data/test_ratings.csv")
    parser.add_argument("--output", default="outputs/evaluation_metrics.json")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Evaluation device.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-batches", type=int, default=None)
    return parser.parse_args()


def load_model(config: Dict[str, object], weights_path: str | Path, device: torch.device) -> MovieRecommenderModel:
    """Create a model and load safetensors weights."""
    model = build_model(config).to(device)
    state_dict = load_safetensors(weights_path)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_safetensors(path: str | Path) -> Dict[str, Tensor]:
    """Load tensors from a safetensors file without requiring extra packages."""
    content = bytearray(Path(path).read_bytes())
    if len(content) < 8:
        raise ValueError(f"Invalid safetensors file: {path}")

    header_size = struct.unpack("<Q", content[:8])[0]
    header_start = 8
    header_end = header_start + header_size
    header = json.loads(content[header_start:header_end])
    tensor_data = memoryview(content)[header_end:]

    tensors: Dict[str, Tensor] = {}
    for name, metadata in header.items():
        if name == "__metadata__":
            continue

        start, end = metadata["data_offsets"]
        dtype = torch_dtype(metadata["dtype"])
        shape = tuple(metadata["shape"])
        raw = tensor_data[start:end]
        tensors[name] = torch.frombuffer(raw, dtype=dtype).clone().reshape(shape)

    return tensors


def torch_dtype(dtype_name: str) -> torch.dtype:
    """Map a safetensors dtype name to a torch dtype."""
    dtype_map = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    try:
        return dtype_map[dtype_name]
    except KeyError as exc:
        raise TypeError(f"Unsupported safetensors dtype: {dtype_name}") from exc


@torch.no_grad()
def evaluate_split(
    model: MovieRecommenderModel,
    dataloader: DataLoader,
    device: torch.device,
    top_k: int = 10,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate one split and return classification plus ranking metrics."""
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_examples = 0
    correct = 0
    predictions: List[Prediction] = []

    for batch_index, batch in enumerate(dataloader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        batch = {key: value.to(device) for key, value in batch.items()}
        targets = batch["target"]
        logits = model(**samples_to_model_inputs(batch))
        loss = criterion(logits, targets)
        probs = torch.sigmoid(logits)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        correct += count_correct_predictions(logits, targets)

        user_ids = batch["user_id"].detach().cpu().tolist()
        for user_id, score, target in zip(
            user_ids,
            probs.detach().cpu().tolist(),
            targets.detach().cpu().tolist(),
        ):
            predictions.append((int(user_id), float(score), float(target)))

    metrics = classification_metrics(
        total_loss=total_loss,
        total_examples=total_examples,
        correct=correct,
        predictions=predictions,
    )
    metrics.update(ranking_metrics(predictions, top_k=top_k))
    return metrics


def classification_metrics(
    total_loss: float,
    total_examples: int,
    correct: int,
    predictions: Iterable[Prediction],
) -> Dict[str, float]:
    """Compute loss, accuracy, and ROC-AUC."""
    predictions = list(predictions)
    targets = [target for _, _, target in predictions]
    scores = [score for _, score, _ in predictions]

    if total_examples == 0:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "roc_auc": 0.0,
        }

    return {
        "loss": total_loss / total_examples,
        "accuracy": correct / total_examples,
        "roc_auc": roc_auc_score(targets, scores),
    }


def roc_auc_score(targets: List[float], scores: List[float]) -> float:
    """Compute binary ROC-AUC with average ranks for tied scores."""
    positives = sum(1 for target in targets if target >= 0.5)
    negatives = len(targets) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    ranked = sorted(zip(scores, targets), key=lambda item: item[0])
    rank_sum_positive = 0.0
    index = 0

    while index < len(ranked):
        tie_end = index + 1
        while tie_end < len(ranked) and ranked[tie_end][0] == ranked[index][0]:
            tie_end += 1

        average_rank = (index + 1 + tie_end) / 2.0
        positive_in_tie = sum(1 for _, target in ranked[index:tie_end] if target >= 0.5)
        rank_sum_positive += average_rank * positive_in_tie
        index = tie_end

    auc = (rank_sum_positive - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def ranking_metrics(predictions: Iterable[Prediction], top_k: int = 10) -> Dict[str, float]:
    """Compute macro precision@K, recall@K, and hit_rate@K per user."""
    by_user: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    for user_id, score, target in predictions:
        by_user[user_id].append((score, target))

    precision_values = []
    recall_values = []
    hit_values = []

    for user_predictions in by_user.values():
        ranked = sorted(user_predictions, key=lambda item: item[0], reverse=True)
        top_items = ranked[:top_k]
        relevant_total = sum(1 for _, target in ranked if target >= 0.5)
        relevant_at_k = sum(1 for _, target in top_items if target >= 0.5)

        denominator = min(top_k, len(ranked))
        precision_values.append(relevant_at_k / denominator if denominator else 0.0)

        if relevant_total > 0:
            recall_values.append(relevant_at_k / relevant_total)
            hit_values.append(1.0 if relevant_at_k > 0 else 0.0)

    return {
        f"precision@{top_k}": mean(precision_values),
        f"recall@{top_k}": mean(recall_values),
        f"hit_rate@{top_k}": mean(hit_values),
    }


def mean(values: List[float]) -> float:
    """Return the arithmetic mean or 0.0 for an empty list."""
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def build_eval_dataloaders(
    args: argparse.Namespace,
    config: Dict[str, object],
) -> Dict[str, DataLoader]:
    """Build val and test dataloaders with correct historical context."""
    batch_size = int(args.batch_size or config.get("batch_size", 256))

    val_dataset = load_dataset(
        args.val_ratings,
        movies_path=args.movies,
        seed_ratings_path=args.train_ratings,
        config=config,
    )
    test_dataset = load_dataset(
        args.test_ratings,
        movies_path=args.movies,
        seed_ratings_path=[args.train_ratings, args.val_ratings],
        config=config,
    )

    return {
        "val": create_dataloader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        ),
        "test": create_dataloader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        ),
    }


def evaluate(args: argparse.Namespace) -> Dict[str, Dict[str, float]]:
    """Run evaluation for validation and test splits."""
    config = load_json(args.config)
    device = select_device(args.device)
    model = load_model(config, args.weights, device)
    dataloaders = build_eval_dataloaders(args, config)

    results = {}
    for split_name, dataloader in dataloaders.items():
        metrics = evaluate_split(
            model=model,
            dataloader=dataloader,
            device=device,
            top_k=args.top_k,
            max_batches=args.limit_batches,
        )
        results[split_name] = metrics
        print_metrics(split_name, metrics)

    save_json(results, args.output)
    print(f"Metrics saved to: {args.output}")
    return results


def print_metrics(split_name: str, metrics: Dict[str, float]) -> None:
    """Print metrics in a compact readable format."""
    print(f"{split_name}:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def main() -> None:
    """Run model evaluation."""
    evaluate(parse_args())


if __name__ == "__main__":
    main()
