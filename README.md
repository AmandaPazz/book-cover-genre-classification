# Book Cover Genre Classification

This project classifies a book's literary genre from its cover image. The dataset is built by the project itself from the Open Library API and covers books published from 2000 to 2026. The project compares three approaches: hand-crafted image features with a linear model, a custom CNN, and transfer learning.

## Repository layout

```
configs/      Pipeline settings and genre taxonomy rules (YAML)
docs/         Project documentation (data sources)
notebooks/    Colab notebook that runs the data pipeline
src/pipeline/ Data pipeline steps 1 to 5
src/utils/    Shared helpers: config, HTTP client, checkpoints, logging
tests/        Pytest tests
```

## Setup

Local (Windows, Python 3.12):

```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Google Colab: open `notebooks/run_pipeline_colab.ipynb` and run it. Do not reinstall torch there; use the version Colab already provides.

## Data pipeline

Run the steps in order from the repository root. Each step accepts `--data-dir` to choose where the data is stored (default: `data/`).

1. Collect book metadata from the Open Library Search API:
   `python -m src.pipeline.step1_collect_metadata --data-dir <path>`
2. Consolidate genre labels per work:
   `python -m src.pipeline.step2_consolidate_labels --data-dir <path>`
   Then keep only books with exactly one genre (non_fiction excluded), at most 700 per genre:
   `python -m src.pipeline.step2b_select_single_label --data-dir <path> [--max-per-genre 700]`
3. Download the covers:
   `python -m src.pipeline.step3_download_covers --data-dir <path>`
4. Validate images, remove placeholders and duplicates:
   `python -m src.pipeline.step4_validate_clean --data-dir <path>`
5. Split the dataset and write a report:
   `python -m src.pipeline.step5_split_and_report --data-dir <path>`

The dataset is single-label by default (`split.label_mode: "single"` in `configs/dataset_config.yaml`): step 5 drops books that ended up with more than one genre after deduplication and balances all genres to the smallest one. Set it to `"multi"` for the original multi-label split.

Data sources and usage terms are described in `docs/data_sources.md`.

## Tests

```
python -m pytest -q
```
