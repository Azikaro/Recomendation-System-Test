# Movie Reviews Recommendation Project

Project structure for training, evaluating, indexing, and running recommendations on a movie reviews dataset.

## Structure

- `configs/config.json` - main project configuration.
- `src/dataset.py` - dataset loading and preprocessing.
- `src/model.py` - model creation code.
- `src/train.py` - training entry point.
- `src/evaluate.py` - evaluation entry point.
- `src/recommend.py` - recommendation entry point.
- `src/build_faiss_index.py` - FAISS index builder.
- `src/utils.py` - shared helpers.
- `checkpoints/` - training checkpoints.
- `models/final_model/` - exported final model.
- `indexes/` - generated vector indexes.
- `outputs/` - reports, predictions, and recommendation outputs.
