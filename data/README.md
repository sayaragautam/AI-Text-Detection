# Data

The dataset is **not** stored in Git (the CSV files are about 90 MB).

It is downloaded automatically the first time you run `python src/train.py`
or `python src/data.py`:

- Source: https://huggingface.co/datasets/inokusan/human_ai_text_classification
- `data/raw/train.csv` and `data/raw/test.csv`: the original data, saved once and never changed.
- `data/processed/train_clean.csv` and `data/processed/test_clean.csv`: after cleaning
  (see `src/data.py` and `notebooks/01_eda.ipynb`).
