"""Neural movie recommender architecture."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from torch import Tensor, nn


class MovieRecommenderModel(nn.Module):
    """Attention-based recommender for scoring candidate movies.

    The model converts a user's rated movie context into a single taste vector,
    then combines that vector with a candidate movie representation and predicts
    the probability that the user will like the candidate.
    """

    def __init__(
        self,
        num_movies: int,
        num_genres: int,
        d_model: int = 128,
        movie_embedding_dim: int = 128,
        rating_embedding_dim: int = 128,
        num_attention_heads: int = 4,
        num_transformer_layers: int = 2,
        mlp_hidden_dim: int = 256,
        dropout: float = 0.1,
        max_context_movies: int = 10,
    ) -> None:
        super().__init__()

        self.num_movies = num_movies
        self.num_genres = num_genres
        self.d_model = d_model
        self.max_context_movies = max_context_movies

        self.movie_embedding = nn.Embedding(
            num_embeddings=num_movies + 1,
            embedding_dim=movie_embedding_dim,
            padding_idx=0,
        )
        self.rating_embedding = nn.Embedding(
            num_embeddings=6,
            embedding_dim=rating_embedding_dim,
            padding_idx=0,
        )
        self.genre_projection = nn.Linear(num_genres, d_model)

        self.context_projection = nn.Sequential(
            nn.Linear(movie_embedding_dim + rating_embedding_dim + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.candidate_projection = nn.Sequential(
            nn.Linear(movie_embedding_dim + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.position_embedding = nn.Embedding(max_context_movies, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_attention_heads,
            dim_feedforward=mlp_hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_transformer_layers,
            enable_nested_tensor=False,
        )

        self.pooling_norm = nn.LayerNorm(d_model)
        self.mlp_scorer = nn.Sequential(
            nn.Linear(d_model * 2, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim // 2, 1),
        )

    def forward(
        self,
        context_movie_ids: Tensor,
        context_ratings: Tensor,
        context_genres: Tensor,
        candidate_movie_ids: Tensor,
        candidate_genres: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return like logits for candidate movies.

        Args:
            context_movie_ids: Tensor of shape ``[batch_size, context_len]``.
                Use ``0`` as padding and movie ids ``1..num_movies`` for real
                movies.
            context_ratings: Tensor of shape ``[batch_size, context_len]``.
                Use ``0`` as padding and ratings ``1..5`` for real ratings.
            context_genres: Tensor of shape
                ``[batch_size, context_len, num_genres]`` with genre one-hot or
                multi-hot vectors.
            candidate_movie_ids: Tensor of shape ``[batch_size]``.
            candidate_genres: Tensor of shape ``[batch_size, num_genres]``.
            context_mask: Optional boolean tensor of shape
                ``[batch_size, context_len]`` where ``True`` means a valid
                context token. If omitted, the mask is inferred from non-zero
                movie ids and ratings.

        Returns:
            Tensor of shape ``[batch_size]`` with raw logits. Apply
            ``torch.sigmoid`` to convert them to probabilities.
        """
        if context_movie_ids.ndim != 2:
            raise ValueError("context_movie_ids must have shape [batch_size, context_len].")
        if context_ratings.shape != context_movie_ids.shape:
            raise ValueError("context_ratings must have the same shape as context_movie_ids.")
        if context_genres.shape[:2] != context_movie_ids.shape:
            raise ValueError("context_genres must have shape [batch_size, context_len, num_genres].")
        if context_genres.shape[-1] != self.num_genres:
            raise ValueError(f"context_genres last dimension must be {self.num_genres}.")
        if candidate_genres.shape[-1] != self.num_genres:
            raise ValueError(f"candidate_genres last dimension must be {self.num_genres}.")

        context_movie_ids = context_movie_ids.long()
        context_ratings = context_ratings.long()
        candidate_movie_ids = candidate_movie_ids.long()
        context_genres = context_genres.float()
        candidate_genres = candidate_genres.float()

        if context_mask is None:
            context_mask = (context_movie_ids > 0) & (context_ratings > 0)
        else:
            context_mask = context_mask.bool()

        context_len = context_movie_ids.size(1)
        if context_len > self.max_context_movies:
            raise ValueError(
                f"context_len={context_len} exceeds max_context_movies={self.max_context_movies}."
            )

        movie_tokens = self.movie_embedding(context_movie_ids)
        rating_tokens = self.rating_embedding(context_ratings.clamp(min=0, max=5))
        genre_tokens = self.genre_projection(context_genres)

        context_tokens = torch.cat([movie_tokens, rating_tokens, genre_tokens], dim=-1)
        context_tokens = self.context_projection(context_tokens)

        positions = torch.arange(context_len, device=context_movie_ids.device)
        context_tokens = context_tokens + self.position_embedding(positions).unsqueeze(0)
        context_tokens = context_tokens * context_mask.unsqueeze(-1)

        encoded_context = self.transformer_encoder(
            context_tokens,
            src_key_padding_mask=~context_mask,
        )
        user_taste_vector = self._masked_mean_pool(encoded_context, context_mask)
        user_taste_vector = self.pooling_norm(user_taste_vector)

        candidate_movie_vector = self.movie_embedding(candidate_movie_ids)
        candidate_genre_vector = self.genre_projection(candidate_genres)
        candidate_vector = self.candidate_projection(
            torch.cat([candidate_movie_vector, candidate_genre_vector], dim=-1)
        )

        score_input = torch.cat([user_taste_vector, candidate_vector], dim=-1)
        return self.mlp_scorer(score_input).squeeze(-1)

    def predict_proba(
        self,
        context_movie_ids: Tensor,
        context_ratings: Tensor,
        context_genres: Tensor,
        candidate_movie_ids: Tensor,
        candidate_genres: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return like probabilities for candidate movies."""
        logits = self.forward(
            context_movie_ids=context_movie_ids,
            context_ratings=context_ratings,
            context_genres=context_genres,
            candidate_movie_ids=candidate_movie_ids,
            candidate_genres=candidate_genres,
            context_mask=context_mask,
        )
        return torch.sigmoid(logits)

    @staticmethod
    def _masked_mean_pool(tokens: Tensor, mask: Tensor) -> Tensor:
        """Pool sequence tokens into one user taste vector."""
        mask_float = mask.unsqueeze(-1).float()
        token_sum = (tokens * mask_float).sum(dim=1)
        token_count = mask_float.sum(dim=1).clamp(min=1.0)
        return token_sum / token_count


def build_model(config: Dict[str, Any]) -> MovieRecommenderModel:
    """Create a ``MovieRecommenderModel`` from the project config."""
    return MovieRecommenderModel(
        num_movies=config["num_movies"],
        num_genres=config["num_genres"],
        d_model=config.get("d_model", 128),
        movie_embedding_dim=config.get("movie_embedding_dim", 128),
        rating_embedding_dim=config.get("rating_embedding_dim", 128),
        num_attention_heads=config.get("num_attention_heads", 4),
        num_transformer_layers=config.get("num_transformer_layers", 2),
        mlp_hidden_dim=config.get("mlp_hidden_dim", 256),
        dropout=config.get("dropout", 0.1),
        max_context_movies=config.get("max_context_movies", 10),
    )
