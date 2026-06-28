"""Dataset utilities for converting movie CSV files into training examples."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class RatingEvent:
    """One historical user rating used inside a context window."""

    movie_id: int
    rating: int


@dataclass(frozen=True)
class TrainingExample:
    """One candidate prediction example."""

    user_id: int
    context: Tuple[RatingEvent, ...]
    candidate_movie_id: int
    target: float


class MovieRatingsDataset(Dataset):
    """Build training samples from ratings and movie metadata CSV files.

    Each item has the shape expected by ``MovieRecommenderModel``:

    - ``context_movie_ids``: ``[max_context_movies]``
    - ``context_ratings``: ``[max_context_movies]``
    - ``context_genres``: ``[max_context_movies, num_genres]``
    - ``candidate_movie_ids``: scalar movie id
    - ``candidate_genres``: ``[num_genres]``
    - ``context_mask``: ``[max_context_movies]``
    - ``target``: scalar ``liked`` label

    For a candidate rating, the context is built only from that user's previous
    ratings in chronological order. This prevents leaking the target movie into
    the user's taste vector.
    """

    def __init__(
        self,
        ratings_path: str | Path,
        movies_path: str | Path = "data/movies.csv",
        seed_ratings_path: str | Path | Sequence[str | Path] | None = None,
        max_context_movies: int = 10,
        min_context_movies: Optional[int] = None,
        genre_columns: Optional[Sequence[str]] = None,
        sort_column: str = "timestamp",
    ) -> None:
        self.ratings_path = Path(ratings_path)
        self.movies_path = Path(movies_path)
        self.seed_ratings_paths = normalize_paths(seed_ratings_path)
        self.max_context_movies = max_context_movies
        self.min_context_movies = (
            max_context_movies if min_context_movies is None else min_context_movies
        )
        self.sort_column = sort_column

        if self.max_context_movies <= 0:
            raise ValueError("max_context_movies must be positive.")
        if self.min_context_movies < 0:
            raise ValueError("min_context_movies cannot be negative.")
        if self.min_context_movies > self.max_context_movies:
            raise ValueError("min_context_movies cannot exceed max_context_movies.")

        movies = read_csv_rows(self.movies_path)
        ratings = read_csv_rows(self.ratings_path)
        seed_ratings = []
        for seed_path in self.seed_ratings_paths:
            seed_ratings.extend(read_csv_rows(seed_path))

        self.genre_columns = list(genre_columns) if genre_columns else infer_genre_columns(movies)
        self.num_genres = len(self.genre_columns)
        self.genre_matrix = build_genre_matrix(movies, self.genre_columns)
        self.examples = self._build_examples(ratings, seed_ratings=seed_ratings)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        example = self.examples[index]

        context_movie_ids = torch.zeros(self.max_context_movies, dtype=torch.long)
        context_ratings = torch.zeros(self.max_context_movies, dtype=torch.long)
        context_mask = torch.zeros(self.max_context_movies, dtype=torch.bool)

        for position, event in enumerate(example.context):
            context_movie_ids[position] = event.movie_id
            context_ratings[position] = event.rating
            context_mask[position] = True

        context_genres = self.genre_matrix[context_movie_ids]
        candidate_movie_id = torch.tensor(example.candidate_movie_id, dtype=torch.long)
        candidate_genres = self.genre_matrix[candidate_movie_id]
        target = torch.tensor(example.target, dtype=torch.float32)

        return {
            "user_id": torch.tensor(example.user_id, dtype=torch.long),
            "context_movie_ids": context_movie_ids,
            "context_ratings": context_ratings,
            "context_genres": context_genres,
            "candidate_movie_ids": candidate_movie_id,
            "candidate_genres": candidate_genres,
            "context_mask": context_mask,
            "target": target,
        }

    def _build_examples(
        self,
        ratings: List[Dict[str, str]],
        seed_ratings: Optional[List[Dict[str, str]]] = None,
    ) -> List[TrainingExample]:
        required_columns = {"user_id", "movie_id", "rating", "liked"}
        ensure_columns(ratings, required_columns, source="Ratings CSV")
        if seed_ratings:
            ensure_columns(seed_ratings, required_columns, source="Seed ratings CSV")

        has_sort_column = bool(ratings) and self.sort_column in ratings[0]
        ratings = sorted(
            ratings,
            key=lambda row: (
                int(row["user_id"]),
                row[self.sort_column] if has_sort_column else "",
            ),
        )
        seed_history_by_user = self._build_seed_history(seed_ratings or [])

        examples: List[TrainingExample] = []
        for user_rows in group_rows_by_user(ratings):
            user_id = user_rows[0]["user_id"]
            history = list(seed_history_by_user.get(user_id, []))

            for row in user_rows:
                candidate_movie_id = int(row["movie_id"])
                target = float(row["liked"])

                if len(history) >= self.min_context_movies:
                    context = tuple(history[-self.max_context_movies :])
                    examples.append(
                        TrainingExample(
                            user_id=int(user_id),
                            context=context,
                            candidate_movie_id=candidate_movie_id,
                            target=target,
                        )
                    )

                history.append(
                    RatingEvent(
                        movie_id=candidate_movie_id,
                        rating=int(row["rating"]),
                    )
                )

        return examples

    def _build_seed_history(self, seed_ratings: List[Dict[str, str]]) -> Dict[str, List[RatingEvent]]:
        """Build per-user history from earlier ratings such as the train split."""
        if not seed_ratings:
            return {}

        has_sort_column = self.sort_column in seed_ratings[0]
        seed_ratings = sorted(
            seed_ratings,
            key=lambda row: (
                int(row["user_id"]),
                row[self.sort_column] if has_sort_column else "",
            ),
        )

        seed_history_by_user: Dict[str, List[RatingEvent]] = {}
        for user_rows in group_rows_by_user(seed_ratings):
            user_id = user_rows[0]["user_id"]
            seed_history_by_user[user_id] = [
                RatingEvent(
                    movie_id=int(row["movie_id"]),
                    rating=int(row["rating"]),
                )
                for row in user_rows
            ]

        return seed_history_by_user


def read_csv_rows(path: str | Path) -> List[Dict[str, str]]:
    """Read a CSV file into a list of dictionaries."""
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def normalize_paths(paths: str | Path | Sequence[str | Path] | None) -> List[Path]:
    """Normalize one path, many paths, or no paths into a list of Path objects."""
    if paths is None:
        return []
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(path) for path in paths]


def ensure_columns(rows: List[Dict[str, str]], columns: Iterable[str], source: str) -> None:
    """Validate that a CSV row set contains required columns."""
    if not rows:
        raise ValueError(f"{source} is empty.")

    missing_columns = set(columns) - set(rows[0].keys())
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{source} is missing required columns: {missing}.")


def group_rows_by_user(rows: List[Dict[str, str]]) -> Iterable[List[Dict[str, str]]]:
    """Yield consecutive rows belonging to the same user."""
    current_user_id: Optional[str] = None
    current_rows: List[Dict[str, str]] = []

    for row in rows:
        user_id = row["user_id"]
        if current_user_id is None:
            current_user_id = user_id
        if user_id != current_user_id:
            yield current_rows
            current_user_id = user_id
            current_rows = []
        current_rows.append(row)

    if current_rows:
        yield current_rows


def infer_genre_columns(movies: List[Dict[str, str]]) -> List[str]:
    """Return genre one-hot column names from movie rows."""
    if not movies:
        raise ValueError("Movies CSV is empty.")

    genre_columns = [column for column in movies[0].keys() if column.startswith("genre_")]
    if not genre_columns:
        raise ValueError("No genre columns found. Expected columns like 'genre_Action'.")
    return genre_columns


def build_genre_matrix(movies: List[Dict[str, str]], genre_columns: Sequence[str]) -> Tensor:
    """Create a tensor where row ``movie_id`` contains that movie's genre vector."""
    required_columns = {"movie_id", *genre_columns}
    ensure_columns(movies, required_columns, source="Movies CSV")

    max_movie_id = max(int(row["movie_id"]) for row in movies)
    genre_matrix = torch.zeros(max_movie_id + 1, len(genre_columns), dtype=torch.float32)

    for row in movies:
        movie_id = int(row["movie_id"])
        genre_matrix[movie_id] = torch.tensor(
            [float(row[column]) for column in genre_columns],
            dtype=torch.float32,
        )

    return genre_matrix


def load_dataset(
    path: str | Path,
    movies_path: str | Path = "data/movies.csv",
    seed_ratings_path: str | Path | Sequence[str | Path] | None = None,
    config: Optional[Dict[str, Any]] = None,
    min_context_movies: Optional[int] = None,
) -> MovieRatingsDataset:
    """Load a ratings CSV as a ``MovieRatingsDataset``.

    Args:
        path: Ratings CSV path, for example ``data/train_ratings.csv``.
        movies_path: Movie metadata CSV path with ``genre_*`` columns.
        seed_ratings_path: Optional earlier ratings CSV used as initial history.
            This is useful for validation/test splits, where each row still
            needs prior user ratings as context.
        config: Optional project config. ``max_context_movies`` is read from it.
        min_context_movies: Minimum previous ratings required to create a sample.
            If omitted, it defaults to ``max_context_movies`` for full 10-film
            contexts.
    """
    max_context_movies = 10
    if config is not None:
        max_context_movies = int(config.get("max_context_movies", max_context_movies))

    return MovieRatingsDataset(
        ratings_path=path,
        movies_path=movies_path,
        seed_ratings_path=seed_ratings_path,
        max_context_movies=max_context_movies,
        min_context_movies=min_context_movies,
    )


def create_dataloader(
    dataset: MovieRatingsDataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a PyTorch dataloader for the recommender dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def samples_to_model_inputs(batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Select only the keys consumed by ``MovieRecommenderModel.forward``."""
    return {
        "context_movie_ids": batch["context_movie_ids"],
        "context_ratings": batch["context_ratings"],
        "context_genres": batch["context_genres"],
        "candidate_movie_ids": batch["candidate_movie_ids"],
        "candidate_genres": batch["candidate_genres"],
        "context_mask": batch["context_mask"],
    }


def describe_sample(
    sample: Dict[str, Tensor],
    movie_titles: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Return a human-readable view of one dataset item for debugging."""
    movie_titles = movie_titles or {}

    context = []
    for movie_id, rating, is_valid in zip(
        sample["context_movie_ids"].tolist(),
        sample["context_ratings"].tolist(),
        sample["context_mask"].tolist(),
    ):
        if not is_valid:
            continue
        context.append(
            {
                "movie_id": movie_id,
                "title": movie_titles.get(movie_id),
                "rating": rating,
            }
        )

    candidate_movie_id = int(sample["candidate_movie_ids"].item())
    return {
        "user_id": int(sample["user_id"].item()),
        "context": context,
        "candidate": {
            "movie_id": candidate_movie_id,
            "title": movie_titles.get(candidate_movie_id),
        },
        "target": float(sample["target"].item()),
    }


def load_movie_titles(movies_path: str | Path = "data/movies.csv") -> Dict[int, str]:
    """Load a ``movie_id -> title`` mapping for debugging and demos."""
    movies = read_csv_rows(movies_path)
    ensure_columns(movies, {"movie_id", "title"}, source="Movies CSV")
    return {int(row["movie_id"]): str(row["title"]) for row in movies}


def iter_debug_samples(
    dataset: MovieRatingsDataset,
    limit: int = 3,
    movie_titles: Optional[Dict[int, str]] = None,
) -> Iterable[Dict[str, Any]]:
    """Yield a few readable samples for quick inspection."""
    for index in range(min(limit, len(dataset))):
        yield describe_sample(dataset[index], movie_titles=movie_titles)
