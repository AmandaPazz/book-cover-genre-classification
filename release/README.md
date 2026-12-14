# Public release

This folder contains everything published outside GitHub: the Kaggle dataset and notebook, and the Hugging Face model,
dataset and demo. Cover images are **not** part of any release. They are copyrighted by their publishers, so every
release ships only metadata, labels, splits and the Open Library cover id of each book.

```
release/
├── make_release.py            builds the public files from the private project artifacts
├── kaggle/
│   ├── dataset-card.md        Kaggle dataset metadata and description
│   ├── cover_banner.png       Kaggle dataset cover image
│   └── judging-a-book-by-its-cover.ipynb   companion notebook (reproduces the test metrics)
└── huggingface/
    ├── models/
    │   ├── linear/            model card: hand-crafted features + logistic regression
    │   ├── cnn/               model card: custom CNN trained from scratch
    │   └── resnet18/          model card and config: fine-tuned ResNet18 (final model)
    ├── dataset/               dataset card (train / validation / test CSV files)
    └── space/                 Gradio demo: the three models side by side, with Grad-CAM
```

## Building the public files

`make_release.py` reads the dataset manifest produced by the data pipeline (`processed/dataset_manifest.csv`) and
the checkpoints saved by notebooks 01 to 04:

```bash
python release/make_release.py <dataset_manifest.csv> <outputs/final/model.pt> \
    <outputs/custom_cnn/model.pt> <outputs/features_linear/model.joblib> <output_dir>
```

It writes:

| File | Used by |
|---|---|
| `book_covers.csv` | Kaggle dataset |
| `train.csv`, `validation.csv`, `test.csv` | Hugging Face dataset |
| `resnet18_book_genre.safetensors` | Kaggle dataset and Hugging Face ResNet18 model |
| `cnn_book_genre.safetensors` | Hugging Face CNN model |
| `linear_book_genre.safetensors` | Hugging Face linear model (plain arrays, no pickle) |

The script checks that the table has 9,234 unique books, rejects checkpoints from earlier runs (wrong ResNet18 head
or CNN architecture), and verifies that the exported linear model reproduces the scikit-learn probabilities.

## What goes where

| Destination | Files |
|---|---|
| Kaggle dataset | `book_covers.csv`, `resnet18_book_genre.safetensors`, `paper/judging-a-book-by-its-cover.pdf` |
| Kaggle notebook | `kaggle/judging-a-book-by-its-cover.ipynb` (needs internet access to download covers from Open Library) |
| Hugging Face models | `huggingface/models/<name>/*` plus the matching `.safetensors` file; the paper PDF goes in the ResNet18 repository |
| Hugging Face dataset | `huggingface/dataset/README.md`, `train.csv`, `validation.csv`, `test.csv` |
| Hugging Face Space | `huggingface/space/*` (downloads the weights from the model repository) |

## Licenses

Labels, splits, curation and model weights: CC BY-NC 4.0 on Hugging Face and CC BY-NC-SA 4.0 on Kaggle, which is the
closest non-commercial option Kaggle offers. Book metadata comes from [Open Library](https://openlibrary.org). Cover
images are not redistributed.
