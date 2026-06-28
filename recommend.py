"""Recommendation entry point for scoring unseen movies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from torch import Tensor

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.dataset import build_genre_matrix, infer_genre_columns, read_csv_rows
from src.evaluate import load_model
from src.train import select_device
from src.utils import load_json, save_json


RatingInput = Dict[str, int]
MovieRow = Dict[str, str]


def parse_args() -> argparse.Namespace:
    """Parse recommendation command line arguments."""
    parser = argparse.ArgumentParser(description="Generate top-K movie recommendations.")
    parser.add_argument("--config", default="models/final_model/config.json")
    parser.add_argument("--weights", default="models/final_model/model.safetensors")
    parser.add_argument("--movies", default="data/movies.csv")
    parser.add_argument(
        "--ratings",
        default=None,
        help="Path to JSON file with user ratings.",
    )
    parser.add_argument(
        "--ratings-json",
        default=None,
        help="Inline JSON list with user ratings.",
    )
    parser.add_argument("--output", default=None, help="Optional output JSON path.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    return parser.parse_args()


def load_user_ratings(ratings_path: str | None, ratings_json: str | None) -> List[RatingInput]:
    """Load user ratings from a JSON file or inline JSON string."""
    if ratings_json:
        ratings = json.loads(ratings_json)
    elif ratings_path:
        ratings = load_json(ratings_path)
    else:
        ratings = json.load(sys.stdin)

    validate_user_ratings(ratings)
    return ratings


def validate_user_ratings(ratings: object) -> None:
    """Validate recommendation input format."""
    if not isinstance(ratings, list):
        raise ValueError("Ratings input must be a JSON list.")
    if not ratings:
        raise ValueError("Ratings input cannot be empty.")

    seen_movie_ids = set()
    for index, item in enumerate(ratings):
        if not isinstance(item, dict):
            raise ValueError(f"Rating item #{index} must be an object.")
        if "movie_id" not in item or "rating" not in item:
            raise ValueError(f"Rating item #{index} must contain movie_id and rating.")

        movie_id = int(item["movie_id"])
        rating = int(item["rating"])
        if movie_id <= 0:
            raise ValueError(f"movie_id must be positive, got {movie_id}.")
        if rating < 1 or rating > 5:
            raise ValueError(f"rating must be in range 1..5, got {rating}.")
        if movie_id in seen_movie_ids:
            raise ValueError(f"Duplicate movie_id in user ratings: {movie_id}.")
        seen_movie_ids.add(movie_id)


def build_context_tensors(
    ratings: Sequence[RatingInput],
    genre_matrix: Tensor,
    max_context_movies: int,
    device: torch.device,
) -> Dict[str, Tensor]:
    """Convert user ratings into model context tensors."""
    context_ratings = list(ratings)[-max_context_movies:]

    context_movie_ids = torch.zeros(1, max_context_movies, dtype=torch.long)
    context_rating_values = torch.zeros(1, max_context_movies, dtype=torch.long)
    context_mask = torch.zeros(1, max_context_movies, dtype=torch.bool)

    for position, item in enumerate(context_ratings):
        movie_id = int(item["movie_id"])
        rating = int(item["rating"])

        if movie_id >= genre_matrix.size(0):
            raise ValueError(f"movie_id={movie_id} is not present in movies.csv.")

        context_movie_ids[0, position] = movie_id
        context_rating_values[0, position] = rating
        context_mask[0, position] = True

    context_genres = genre_matrix[context_movie_ids]
    return {
        "context_movie_ids": context_movie_ids.to(device),
        "context_ratings": context_rating_values.to(device),
        "context_genres": context_genres.to(device),
        "context_mask": context_mask.to(device),
    }


def recommend_movies(
    ratings: Sequence[RatingInput],
    config: Dict[str, object],
    weights_path: str | Path,
    movies_path: str | Path,
    top_k: int = 10,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> List[Dict[str, object]]:
    """Return top-K recommendations for one user."""
    device = device or torch.device("cpu")
    movies = read_csv_rows(movies_path)
    genre_columns = infer_genre_columns(movies)
    genre_matrix = build_genre_matrix(movies, genre_columns)

    model = load_model(config, weights_path=weights_path, device=device)
    context = build_context_tensors(
        ratings=ratings,
        genre_matrix=genre_matrix,
        max_context_movies=int(config.get("max_context_movies", 10)),
        device=device,
    )

    rated_movie_ids = {int(item["movie_id"]) for item in ratings}
    candidates = [movie for movie in movies if int(movie["movie_id"]) not in rated_movie_ids]

    scored = score_candidates(
        model=model,
        context=context,
        candidates=candidates,
        genre_matrix=genre_matrix,
        batch_size=batch_size,
        device=device,
    )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


@torch.no_grad()
def score_candidates(
    model,
    context: Dict[str, Tensor],
    candidates: Sequence[MovieRow],
    genre_matrix: Tensor,
    batch_size: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    """Score candidate movies in batches."""
    results: List[Dict[str, object]] = []
    genre_matrix = genre_matrix.to(device)

    for start in range(0, len(candidates), batch_size):
        batch_movies = candidates[start : start + batch_size]
        candidate_ids = torch.tensor(
            [int(movie["movie_id"]) for movie in batch_movies],
            dtype=torch.long,
            device=device,
        )
        candidate_genres = genre_matrix[candidate_ids]
        batch_size_actual = candidate_ids.size(0)

        logits = model(
            context_movie_ids=context["context_movie_ids"].expand(batch_size_actual, -1),
            context_ratings=context["context_ratings"].expand(batch_size_actual, -1),
            context_genres=context["context_genres"].expand(batch_size_actual, -1, -1),
            candidate_movie_ids=candidate_ids,
            candidate_genres=candidate_genres,
            context_mask=context["context_mask"].expand(batch_size_actual, -1),
        )
        scores = torch.sigmoid(logits).detach().cpu().tolist()

        for movie, score in zip(batch_movies, scores):
            results.append(
                {
                    "movie_id": int(movie["movie_id"]),
                    "title": movie.get("title", ""),
                    "year": int(movie["year"]) if movie.get("year") else None,
                    "genres": movie.get("genres", ""),
                    "score": float(score),
                }
            )

    return results


def run_recommendation(args: argparse.Namespace) -> List[Dict[str, object]]:
    """Load inputs, run recommendation, and print/save JSON output."""
    ratings = load_user_ratings(args.ratings, args.ratings_json)
    config = load_json(args.config)
    device = select_device(args.device)

    recommendations = recommend_movies(
        ratings=ratings,
        config=config,
        weights_path=args.weights,
        movies_path=args.movies,
        top_k=args.top_k,
        batch_size=args.batch_size,
        device=device,
    )

    if args.output:
        save_json(recommendations, args.output)

    print(json.dumps(recommendations, ensure_ascii=False, indent=2))
    return recommendations


def main() -> None:
    """Generate recommendations."""
    run_recommendation(parse_args())


if __name__ == "__main__":
    main()
