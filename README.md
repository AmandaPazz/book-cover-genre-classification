# Book Cover Genre Classification

This project classifies a book's literary genre across 9 balanced classes from its cover image alone. The dataset is built from scratch via the Open Library API (English books first published from 2000 to 2026) and split 70/15/15 grouped by author to prevent series leakage. The project compares three modeling paradigms — hand-crafted image features with a linear classifier, a custom CNN trained from scratch, and transfer learning — and ships an interactive Streamlit web application for live inference, Grad-CAM explainability, and error auditing.

## Repository layout

```
.streamlit/   Editorial Streamlit theme configuration (light and dark modes)
app/          Multipage Streamlit web application and CCv2 clickable bookshelf
configs/      Pipeline settings and genre taxonomy rules (YAML)
docs/         Data sources and dataset figures
notebooks/    Colab notebooks: data pipeline and modeling (01 to 05)
src/app/      App backend: hybrid COCO + contour book detector, inference, analytics
src/modeling/ Data loading, features, models, training, evaluation, and explainability
src/pipeline/ Data pipeline steps 1 to 5 (plus step 2b single-label selection)
src/utils/    Shared helpers: config, HTTP client, checkpoints, logging, Colab zip copy
tests/        Pytest unit tests (pipeline, modeling, explainability, and app backend)
```

## Setup

Local (Windows, Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To also run the interactive Streamlit web app locally:

```powershell
pip install -r app/requirements_app.txt
```

Google Colab: open `notebooks/run_pipeline_colab.ipynb` and run it. Do not reinstall torch there; use the version Colab already provides.

## Data pipeline

Run the steps in order from the repository root. Each step accepts `--data-dir` to choose where the data is stored (default: `data/`).

1. Collect book metadata from the Open Library Search API:
   `python -m src.pipeline.step1_collect_metadata --data-dir <path>`
2. Consolidate genre labels per work:
   `python -m src.pipeline.step2_consolidate_labels --data-dir <path>`
   Then keep only books with exactly one genre (`non_fiction` excluded), at most 1100 per genre:
   `python -m src.pipeline.step2b_select_single_label --data-dir <path> [--max-per-genre 1100]`
3. Download the covers:
   `python -m src.pipeline.step3_download_covers --data-dir <path>`
4. Validate images, remove placeholders and exact/visual duplicates (MD5 + pHash):
   `python -m src.pipeline.step4_validate_clean --data-dir <path>`
5. Split the dataset (70/15/15 grouped by author) and write a report:
   `python -m src.pipeline.step5_split_and_report --data-dir <path>`

The final balanced dataset contains **9,234 covers** (1,026 per genre): **6,462 train / 1,386 validation / 1,386 test** across `fantasy`, `horror`, `science_fiction`, `thriller_mystery`, `romance`, `memoir_biography`, `history`, `comics_graphic_novels`, and `self_help_psychology`.

Data sources and usage terms are described in `docs/data_sources.md`.

## Running on Colab

1. Open the notebook from GitHub in Colab, then use File > Save a copy in Drive and work in that copy.
2. Add a Colab secret named `GITHUB_TOKEN` (key icon in the left bar) with a GitHub token that can read this private repository, and allow the notebook to access it.
3. In Google Drive, add shortcuts to My Drive for the shared `tasi-book-covers` folder and for `tasi_images_clean.zip`. The notebooks expect `/content/drive/MyDrive/tasi-book-covers` and `/content/drive/MyDrive/tasi_images_clean.zip`.
4. Choose the runtime under Runtime > Change runtime type: CPU for 01, T4 GPU for 02 to 05.
5. Runtime > Run all.

Run the modeling notebooks in order: 01, 02, 03, 04, then 05 for error explanation. Notebook 04 evaluates the test split once and refuses to evaluate a different model once test results exist.

The setup cell copies the dataset to the Colab disk from `tasi_images_clean.zip` in under 20 seconds (versus ~40 minutes folder by folder from Drive). The last cell of `run_pipeline_colab.ipynb` rebuilds the zip so it always matches the data.

## Modeling & Results

All candidate selection and hyperparameter tuning use only train and validation splits; the test split is evaluated once on the winning candidate in notebook 04.

1. `01_features_linear.ipynb`: 594 hand-crafted features (HSV color histograms, color stats, LBP texture, HOG gradients) with standardized multinomial logistic regression (`C` grid).
2. `02_custom_cnn.ipynb`: Custom CNN trained from scratch on `100x150` covers, refined to an 8-conv VGG-lite architecture (`BatchNorm2d`, `AdaptiveAvgPool2d(2, 2)`, `AdamW`, cosine schedule, label smoothing, train-only augmentation without horizontal flips).
3. `03_transfer_learning.ipynb`: ImageNet-pretrained ResNet18 on `160x240` covers with two-phase training (head warm-up, then regularized `AdamW` fine-tuning of `layer3 + layer4 + fc` with dropout, weight decay, label smoothing, and cosine schedule).
4. `04_final_test.ipynb`: Compares the three candidates on validation, selects the winner by validation macro-F1, and evaluates it once on the held-out test split, saving `final/test_metrics.json`, `final/test_predictions.csv`, and normalized confusion matrices.
5. `05_explain_errors.ipynb`: Self-contained post-hoc audit of the saved test predictions and weights (top confused genre pairs, confidence calibration, Grad-CAM heatmaps, nearest training covers, and per-genre Top-1 vs. Top-3 near-miss analysis).

### Summary of results (9 balanced genres, random chance = 11.1% Top-1 / 33.3% Top-3)

| Approach | Split | Accuracy (Top-1) | Macro-F1 | Top-3 Accuracy |
|---|---|---:|---:|---:|
| `features_linear` (`C=0.01`) | Validation | 30.09% | 29.79% | — |
| `custom_cnn` (VGG-lite, scratch) | Validation | 40.19% | 40.10% | 68.90% |
| `transfer_resnet18` (`reg_adamw_layer3_4`) | Validation | 44.81% | 44.98% | 74.53% |
| **`transfer_resnet18` (final model)** | **Test (once)** | **44.88%** | **44.69%** | **74.10%** |

## Web Application (Streamlit)

The interactive app (`app/streamlit_app.py`) wraps `src/modeling/` and `src/app/` with a 4-page interface (PT-BR / EN toggle):

- **Classify cover:** clickable mystery bookshelf (revealing the true test genre only after prediction) or image upload, optional real-photo hybrid cropping (EXIF orientation fix + `Faster R-CNN MobileNetV3-Large FPN` COCO `book` detector + classical contour/background fallback + manual crop override), interactive Top-3 Grad-CAM viewer, and side-by-side comparison across all three models.
- **Results:** validation progression chart, interactive test confusion matrix (normalized or counts), Top-1 vs. Top-3 per genre, and confidence calibration.
- **Error audit:** interactive Top-5 confused-pair shortcuts, filters by genre/outcome/confidence, paginated cover grid, and on-demand Grad-CAM modal.
- **Dataset & real photos:** curation funnel, 494 cleaning discards, author-grouped split summary, and a batch real-photo tester comparing raw vs. auto-cropped predictions with CSV export.

### Running the web app locally

1. Download and extract the trained weights and metrics from Google Drive so `outputs/` (and optionally `data/` for cover thumbnails) lives at the repository root (or inside `tasi-book-covers/`).
2. Start Streamlit from the repository root:

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

### Deploying on Streamlit Community Cloud

1. Set the main file path to `app/streamlit_app.py` (Streamlit Cloud automatically uses `app/requirements.txt` with CPU-only PyTorch).
2. Under **Advanced settings**, choose **Python 3.12**.
3. Under **Secrets**, set `ASSETS_URL = "https://..."` pointing to a public download link for `deploy_assets.zip` (e.g., a GitHub Release asset or public Google Drive link) so the app automatically downloads the trained weights, metrics, and sample covers on startup.

## Tests

```powershell
python -m pytest -q
```
