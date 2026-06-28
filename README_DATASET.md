# Movie Recommender Dataset v2

Synthetic dataset for a neural movie recommender.

This version is adjusted for a model around ~1M parameters:
- More movie items: 5,000 movies.
- Fewer rating examples than v1: 119,599 ratings.
- Useful for movie embeddings, attention-over-10-rated-films, and ranking experiments.

## Files

- `movies.csv` — movie metadata and genre one-hot features.
- `ratings.csv` — all user/movie ratings.
- `train_ratings.csv` — train split.
- `val_ratings.csv` — validation split.
- `test_ratings.csv` — test split.
- `starter_movies_10.csv` — 10 movies for the website onboarding questionnaire.
- `sample_new_user_10_ratings.csv` — example response format for a new user.
- `mappings.json` — genres, columns, and model-scale hints.
- `dataset_summary.json` — dataset statistics.

## Suggested model scale

For ~1M parameters:

- `num_movies = 5,000`
- `movie_embedding_dim = 128`

Movie embeddings alone:

`5,000 × 128 = 640,000` parameters

Then you still have room for:
- genre projection
- rating embedding
- 1–2 attention layers
- MLP ranker

## Cold-start flow

1. Show `starter_movies_10.csv` to the user.
2. User rates all 10 films.
3. Convert those 10 rated films into tokens.
4. Use attention/MLP to form a temporary taste vector.
5. Score all unseen movies from `movies.csv`.
6. Return top-10.
