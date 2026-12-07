# Book Cover Genre Classification

This project classifies a book's literary genre from its cover image. The dataset is built by the project itself from the Open Library API and covers books published from 2000 to 2026. The project compares three approaches: hand-crafted image features with a linear model, a custom CNN, and transfer learning.

## Repository layout

```
configs/      Pipeline settings and genre taxonomy rules (YAML)
docs/         Data sources and dataset figures
notebooks/    Colab notebooks: data pipeline and modeling (01 to 05)
src/pipeline/ Data pipeline steps 1 to 5
src/modeling/ Data loading, features, models, training and evaluation
src/utils/    Shared helpers: config, HTTP client, checkpoints, logging, Colab data copy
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
   Then keep only books with exactly one genre (non_fiction excluded), at most 1100 per genre:
   `python -m src.pipeline.step2b_select_single_label --data-dir <path> [--max-per-genre 1100]`
3. Download the covers:
   `python -m src.pipeline.step3_download_covers --data-dir <path>`
4. Validate images, remove placeholders and duplicates:
   `python -m src.pipeline.step4_validate_clean --data-dir <path>`
5. Split the dataset and write a report:
   `python -m src.pipeline.step5_split_and_report --data-dir <path>`

The dataset is single-label by default (`split.label_mode: "single"` in `configs/dataset_config.yaml`): step 5 drops books that ended up with more than one genre after deduplication and balances all genres to the smallest one. Set it to `"multi"` for the original multi-label split.

Data sources and usage terms are described in `docs/data_sources.md`.

## Running on Colab

1. Open the notebook from GitHub in Colab, then use File > Save a copy in Drive and work in that copy.
2. Add a Colab secret named `GITHUB_TOKEN` (key icon in the left bar) with a GitHub token that can read this private repository, and allow the notebook to access it.
3. In Google Drive, add shortcuts to My Drive for the shared `tasi-book-covers` folder and for `tasi_images_clean.zip`. The notebooks expect `/content/drive/MyDrive/tasi-book-covers` and `/content/drive/MyDrive/tasi_images_clean.zip`.
4. Choose the runtime under Runtime > Change runtime type: CPU for 01, T4 GPU for 02 to 05.
5. Runtime > Run all.

Run the modeling notebooks in order: 01, 02, 03, 04, then 05 if you want the error analysis. Notebook 04 evaluates the test split and runs only once.

The setup cell copies the dataset to the Colab disk from `tasi_images_clean.zip`, which takes a few minutes. Without the zip it copies the `processed/` and `images/clean/` folders from Drive, which takes about 40 minutes. The last cell of `run_pipeline_colab.ipynb` rebuilds the zip, so it always matches the data.

## Modeling

The modeling notebooks run on Colab and read `processed/dataset_manifest.csv`. Results and weights go to `outputs/` on Google Drive.

1. `01_features_linear.ipynb`: HSV histograms, color statistics, LBP and HOG features with a multinomial logistic regression. Grid over `C`.
2. `02_custom_cnn.ipynb`: a 4-block CNN trained with SGD, train-only augmentation and early stopping. Grid over learning rate and dropout.
3. `03_transfer_learning.ipynb`: ResNet18 with ImageNet weights. Trains the new head first, then fine-tunes `layer4`. Grid over both learning rates.
4. `04_final_test.ipynb`: compares the three candidates on validation, picks the best by validation macro-F1 and evaluates only that model on the test split. It also saves the per-cover test predictions (`final/test_predictions.csv`) and the chosen model.
5. `05_explain_errors.ipynb` (optional): explains the final model's test errors from those saved predictions and weights: most confused genre pairs, confidence, Grad-CAM (CNN or ResNet18 only) and nearest training covers. It never re-selects or re-tunes anything. Figures go to `final/explain/`.

Notebooks 01 to 03 use only the train and val splits. The test split is used once, in notebook 04, on the final model. That notebook refuses to run the test evaluation again once test results exist.

Notebook 05 is self-contained: nothing else imports `src/modeling/explain.py`. To remove it, delete `notebooks/05_explain_errors.ipynb`, `src/modeling/explain.py` and `tests/test_explain.py`.

## Tests

```
python -m pytest -q
```
