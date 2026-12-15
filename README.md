<p align="center">
  <img src="docs/img/banner.png" alt="Judging a Book by Its Cover" width="720">
</p>

<h1 align="center">Judging a Book by Its Cover</h1>

<p align="center">
  <b>Literary genre classification from book cover images</b><br>
  Advanced Topics in Intelligent Systems (TASI) · State University of Southwest Bahia (UESB), Brazil · 2026<br>
  Supervisor: Prof. Charles Abreu Santana
</p>

<p align="center">
  <a href="paper/judging-a-book-by-its-cover.pdf"><b>📄 Paper</b></a> ·
  <a href="#-results"><b>📊 Results</b></a> ·
  <a href="#-reproducing-the-results"><b>⚙️ Reproduce</b></a> ·
  <a href="#-web-application"><b>🖥️ Web app</b></a> ·
  <a href="release"><b>📦 Public release</b></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover"><b>🎮 Live demo</b></a> ·
  <a href="https://huggingface.co/judging-book-covers"><b>🤗 Models and dataset on Hugging Face</b></a> ·
  <a href="https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover"><b>📓 Kaggle notebook</b></a>
</p>

---

## 👥 Authors

| Name |
|---|
| Amanda Oliveira da Paz Santos |
| Ana Clara Veiga Prates |
| Iury Ramos Sodré |
| Luan Alves Lélis Costa |

## 🎯 Problem

Can you tell a book's genre from its cover alone? We frame the question as **multiclass image classification**:

- **Input:** the cover image (RGB).
- **Output:** one of **9 genres**: fantasy, horror, science fiction, thriller/mystery, romance, memoir/biography,
  history, comics/graphic novels and self-help/psychology.
- **Main metric:** **macro-F1** (every genre weighs the same), plus accuracy, top-3 accuracy and the confusion matrix.
  Chance is 11.1% (top-1) and 33.3% (top-3).

## 🗂️ Dataset

We built the dataset from the public [Open Library](https://openlibrary.org) APIs, using English-language books first
published between 2000 and 2026. Cover images belong to their publishers and were used for academic purposes only.
They are **not** included in this repository or in any public release (see [`docs/data_sources.md`](docs/data_sources.md)).

| Stage | Books |
|---|---:|
| Works collected | 22,286 |
| Single-genre works (≤ 1,100 per genre) | 9,900 |
| After cleaning and deduplication (MD5 + pHash) | 9,406 |
| **Final balanced dataset (1,026 per genre)** | **9,234** |
| Train / validation / test (70/15/15, grouped by author) | 6,462 / 1,386 / 1,386 |

The split was fixed **before any training**, using iterative stratification grouped by author, so books by the same
author or from the same series never appear in two splits.

## 🧠 Models

| # | Approach | Summary |
|---|---|---|
| 1 | **Hand-crafted features + logistic regression** | 594 features (HSV histograms, color statistics, LBP and HOG), standardized, grid search over `C` |
| 2 | **Custom CNN (VGG-lite)** | 8 convolutions with BatchNorm, adaptive pooling, dropout, AdamW, label smoothing, and data augmentation without horizontal flips |
| 3 | **Transfer learning with ResNet18** | ImageNet weights, two-phase training (head only, then fine-tuning `layer3+layer4`), 160×240 px inputs |

Model and hyperparameter selection used **only the training and validation sets**. The test set was evaluated **once**,
on the winning model only. Notebook 04 has a lock that prevents evaluating any other model on test afterwards.

## 📊 Results

| Model | Split | Accuracy | Macro-F1 | Top-3 |
|---|---|---:|---:|---:|
| Hand-crafted features + logistic regression (`C=0.01`) | Validation | 30.09% | 29.79% | — |
| Custom CNN (VGG-lite) | Validation | 40.19% | 40.10% | 68.90% |
| ResNet18 (fine-tuning `layer3+4`) | Validation | 44.81% | 44.98% | 74.53% |
| **ResNet18, final model** | **Test (once)** | **44.88%** | **44.69%** | **74.10%** |

The final model is **4× better than chance**, and for 3 out of 4 covers the true genre is among its top three
guesses. A leakage check removed the 58 test covers whose author or title also appears in training: macro-F1 changed
from 44.69% to 44.52%, a negligible effect.

<table>
  <tr>
    <td align="center"><img src="docs/img/confusion_matrix.png" width="420"><br><sub>Row-normalized test confusion matrix</sub></td>
    <td align="center"><img src="docs/img/training_curves.png" width="420"><br><sub>Training curves (CNN and ResNet18)</sub></td>
  </tr>
</table>

### Error analysis

Errors are not random. The most confused pairs are horror → fantasy, science fiction → fantasy, fantasy → horror,
history → self-help and biography → history: these 5 of the 72 off-diagonal cells hold 17% of all errors. Errors
usually come with low confidence. Comics (F1 0.62), self-help (0.53) and romance (0.49) are the easiest genres.
Grad-CAM shows that even the most confident errors are plausible: the model follows the visual conventions it
learned, and the mistake lies in a cover that is atypical for its genre.

<p align="center">
  <img src="docs/img/errors.png" width="720"><br>
  <sub>Covers misclassified by the final model</sub>
</p>

<p align="center">
  <img src="docs/img/gradcam.png" width="720"><br>
  <sub>Grad-CAM: most confident errors (top) and correct romance predictions (bottom)</sub>
</p>

## 🔗 Where everything is

| Resource | Link |
|---|---|
| Paper (English) | [`paper/judging-a-book-by-its-cover.pdf`](paper/judging-a-book-by-its-cover.pdf) |
| Live demo (runs in the browser) | [Hugging Face Space](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) |
| Final model: ResNet18 | [book-cover-genre-resnet18](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) |
| Custom CNN | [book-cover-genre-cnn](https://huggingface.co/judging-book-covers/book-cover-genre-cnn) |
| Hand-crafted features + logistic regression | [book-cover-genre-linear](https://huggingface.co/judging-book-covers/book-cover-genre-linear) |
| Dataset (metadata, labels, splits) | [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) |
| Everything in one place | [Hugging Face organization](https://huggingface.co/judging-book-covers) |
| Notebook that reproduces the results | [Kaggle notebook](https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover) |
| Dataset with the three models' weights | [Kaggle dataset](https://www.kaggle.com/datasets/amandapaz/book-covers-by-genre-9-genres-9-2k-books) |

## ⚠️ Limitations

- **Noisy labels:** genres come from crowd-sourced Open Library subjects mapped by keyword rules, and a third of real
  books belong to more than one genre, while the task is single-label.
- **No reading:** the models see the cover text only as shapes, which explains confusions such as history vs.
  self-help.
- **Population bias:** English-language editions from 2000–2026, mostly US and UK publishing conventions.
- **Shortcuts:** publisher collections with a shared layout may act as shortcuts; their influence was not measured.
- **Catalog images only:** performance on phone photos of physical books was not measured.
- **Licensing:** Open Library metadata is public domain (CC0); cover images belong to their publishers and are not
  redistributed. Labels, splits and weights are released for non-commercial use (CC BY-NC 4.0).

## 📁 Repository structure

```
paper/         Paper (English PDF and LaTeX source) and the original Portuguese report
notebooks/     Colab notebooks: data pipeline and models (01 to 05)
src/pipeline/  Collection, labeling, download, cleaning and split (steps 1 to 5)
src/modeling/  Data loading, features, models, training, evaluation and explainability
src/app/       Web app backend (book detector, inference, analyses)
src/utils/     Utilities: configuration, HTTP client, checkpoints, logging
app/           Streamlit web application (4 pages)
configs/       Pipeline configuration and taxonomy rules (YAML)
docs/          Data sources, dataset statistics and README images
results/       Executed notebooks (PDF), library versions and figures
release/       Public release files for Kaggle and Hugging Face
tests/         Unit tests (pytest)
```

## ⚙️ Reproducing the results

### Local environment (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

### Data pipeline

Run from the repository root. Every step accepts `--data-dir` (default: `data/`).

```bash
python -m src.pipeline.step1_collect_metadata      --data-dir <dir>   # Open Library metadata
python -m src.pipeline.step2_consolidate_labels    --data-dir <dir>   # genres per work
python -m src.pipeline.step2b_select_single_label  --data-dir <dir>   # single-genre works only
python -m src.pipeline.step3_download_covers       --data-dir <dir>   # cover download
python -m src.pipeline.step4_validate_clean        --data-dir <dir>   # cleaning + MD5/pHash
python -m src.pipeline.step5_split_and_report      --data-dir <dir>   # 70/15/15 split grouped by author
```

### Models on Google Colab

1. Open a notebook from GitHub in Colab and save a copy to your Google Drive.
2. Make the dataset folder (`tasi-book-covers`) and the `tasi_images_clean.zip` archive produced by the pipeline
   available in your Drive.
3. Runtime: CPU for notebook 01, T4 GPU for notebooks 02 to 05.
4. Run in order: `01` → `02` → `03` → `04` (test, once) → `05` (error analysis).

Training used a Tesla T4 GPU on Colab with seed 42. Exact library versions are in
[`results/versions/`](results/versions): Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, scikit-learn 1.6.1,
scikit-image 0.25.2 and NumPy 2.4.6.

## 🖥️ Web application

A Streamlit application (`app/streamlit_app.py`) with four pages:

- **Classify a cover:** a shelf of "mystery books" from the test set, or an uploaded image, with top-3, Grad-CAM and a
  comparison of the three models. In real-photo mode, a detector (COCO Faster R-CNN, *book* class, with a
  contour-based crop as a fallback) crops the book before classification.
- **Results:** validation progress, interactive confusion matrix, top-1 vs. top-3 per genre and calibration.
- **Error audit:** most confused pairs, filters and on-demand Grad-CAM.
- **Dataset and real photos:** curation funnel, cleaning discards and a batch tester for real photos.

To run it locally, place the project's `outputs/` folder at the repository root and run:

```powershell
pip install -r app/requirements_app.txt
streamlit run app/streamlit_app.py
```

---

<p align="center"><sub>Academic use only. Cover images are the property of their publishers and are not distributed in this repository.</sub></p>
