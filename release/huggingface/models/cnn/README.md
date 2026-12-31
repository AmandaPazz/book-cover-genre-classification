---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: image-classification
language:
  - en
tags:
  - image-classification
  - book-covers
  - literary-genre
  - cnn
  - from-scratch
datasets:
  - judging-book-covers/book-covers-by-genre
metrics:
  - f1
  - accuracy
model-index:
  - name: book-cover-genre-cnn
    results:
      - task:
          type: image-classification
          name: Book genre classification from covers (9 classes)
        dataset:
          type: judging-book-covers/book-covers-by-genre
          name: Book Covers by Genre
          split: validation
        metrics:
          - type: f1
            name: Macro-F1
            value: 0.401
          - type: accuracy
            name: Accuracy
            value: 0.402
          - type: accuracy
            name: Top-3 accuracy
            value: 0.689
---

# Book Cover Genre Classifier: Custom CNN (VGG-lite)

**Predicts a book's literary genre (9 classes) from its cover image with a CNN trained from scratch.** Validation
macro-F1 **0.401**, accuracy **40.2%** and top-3 accuracy **68.9%**: the middle step between the hand-crafted
baseline and the final fine-tuned ResNet18.

📄 **Paper:** [PDF](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) ·
🖥️ **Demo:** [try it in the browser](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) ·
🗂️ **Dataset:** [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) ·
💻 **Code:** [GitHub](https://github.com/AmandaPazz/book-cover-genre-classification) ·
📚 **All models:** [collection](https://huggingface.co/judging-book-covers) ·
📓 **Kaggle:** [notebook](https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover) and [dataset](https://www.kaggle.com/datasets/amandapaz/book-covers-by-genre-9-genres-9-2k-books)

## Problem

Can a book's literary genre be predicted **from its cover image alone**? Covers follow visual conventions (dark
high-contrast art for horror, couples for romance, line art for comics, plain typography for self-help), but genres
also share aesthetics and the cover text is only seen as shapes. The task is **single-label classification into 9
genres**: fantasy, horror, science fiction, thriller/mystery, romance, memoir/biography, history, comics/graphic
novels and self-help/psychology. The main metric is **macro-F1** (every genre weighs the same); we also report
accuracy and top-3 accuracy. Chance is 11.1% (top-1) and 33.3% (top-3).

## Data

- **Source:** the [Open Library](https://openlibrary.org) Search and Covers APIs: English-language books first
  published 2000–2026. Open Library's catalog metadata is public domain (CC0); the cover images belong to their
  publishers and are **not** redistributed (the dataset lists each book's Open Library cover id).
- **Size:** 22,286 works collected → 9,900 with exactly one of the 9 genres → 9,406 after cleaning (resolution,
  aspect ratio, blank placeholders) and duplicate removal (MD5 and perceptual hash) → **9,234 covers, 1,026 per genre**.
- **Split:** 70/15/15 = **6,462 train / 1,386 validation / 1,386 test** (718/154/154 per genre), fixed before any
  training with iterative stratification **grouped by author**, so an author's series never spans two splits.
- **Dataset card and license:** [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre)
  (labels and splits under CC BY-NC 4.0).

## Method

- **Why this model:** to measure how far a network can go when it learns its own features from ~700 covers per
  genre, without pretraining.
- **Architecture:** four convolutional stages with 32, 64, 128 and 256 filters; each stage has two 3×3 convolutions
  with BatchNorm and ReLU, then 2×2 max pooling (8 convolutions). Adaptive average pooling to 2×2, then a dense
  head: 1,024 → 256 → dropout 0.35 → 9. **1.44M parameters.**
- **Input:** 100×150 px RGB, standardized with the training-set channel mean and standard deviation (stored in the
  weights file as `input_mean` and `input_std`).
- **Training:** cross-entropy with label smoothing 0.05, AdamW (lr 1e-3), cosine schedule, batch size 64, up to 55
  epochs, early stopping (patience 12) on validation macro-F1; best epoch 43. Train-only augmentation: shifts and
  brightness/contrast jitter, **no horizontal flips**. Tesla T4 (Google Colab), seed 42.

### How we got here

| Version | Change and observed problem | Val. macro-F1 |
|---|---|---:|
| v1 | SGD, no BatchNorm, 13,824-value flatten (3.5M parameters in the first dense layer): fast overfitting | 0.321* |
| v2 | BatchNorm and adaptive pooling, SGD: overfitting under control, performance stalled | 0.312 |
| v2b | AdamW, label smoothing and strong augmentation, one convolution per stage: too little capacity | 0.359 |
| **Final** | Two convolutions per stage (VGG-lite), AdamW, basic augmentation | **0.401** |

\* Preliminary run, not re-run under the final protocol.

## Results

| Model | Val. macro-F1 | Val. accuracy | Val. top-3 | Test macro-F1 | Test accuracy | Test top-3 |
|---|---:|---:|---:|---:|---:|---:|
| Chance (uniform guess) | 0.111 | 11.1% | 33.3% | 0.111 | 11.1% | 33.3% |
| [HSV + LBP + HOG + logistic regression](https://huggingface.co/judging-book-covers/book-cover-genre-linear) | 0.298 | 30.1% | – | – | – | – |
| [Custom CNN (VGG-lite)](https://huggingface.co/judging-book-covers/book-cover-genre-cnn) | 0.401 | 40.2% | 68.9% | – | – | – |
| [ResNet18, fine-tuned](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) | **0.450** | **44.8%** | **74.5%** | **0.447** | **44.9%** | **74.1%** |

Models and hyperparameters were selected on validation only; the winner (ResNet18) was evaluated **once** on the
test set, so the other two have no test numbers by design. A later leakage check removed the 58 test covers whose
author or title also appears in training: test macro-F1 went from 0.447 to 0.445.

## Usage

Paste into a Python session (`pip install torch torchvision safetensors scikit-image pillow requests huggingface_hub`).
The model code is `book_models.py`, in this repository.

```python
import io, os, sys
import requests
from huggingface_hub import hf_hub_download
from PIL import Image

repo = 'judging-book-covers/book-cover-genre-cnn'
sys.path.insert(0, os.path.dirname(hf_hub_download(repo, 'book_models.py')))
from book_models import GENRES, CNNModel

model = CNNModel(hf_hub_download(repo, 'cnn_book_genre.safetensors'))
# A real test-set book: "Melinda West: Monster Gunslinger" (K. C. Grifant), labeled horror
cover = Image.open(io.BytesIO(requests.get('https://covers.openlibrary.org/b/id/14707811-L.jpg', timeout=30).content))
probs = model.predict(cover)
print(sorted(((g, round(float(p), 3)) for g, p in zip(GENRES, probs)), key=lambda x: -x[1])[:3])
```

## Files

| File | Content |
|---|---|
| `cnn_book_genre.safetensors` | PyTorch weights plus `input_mean` / `input_std`; architecture flags in the metadata |
| `cnn_book_genre.onnx` | same network for ONNX Runtime with normalization built in (input 1×3×150×100 in [0, 1]); used by the browser demo |
| `book_models.py` | architecture and loading code |
| `config.json` | architecture, input size and the label map (`id2label`, `label2id`) |

## Limitations and biases

- **Noisy labels.** Genres come from crowd-sourced Open Library subjects mapped by keyword rules. A third of real
  books belong to more than one genre; the model is trained single-label and must pick one.
- **No reading.** The models see the title only as shapes, so essays with plain typographic covers (history) are
  often confused with self-help.
- **Population bias.** English-language editions from 2000–2026 and the visual conventions of mostly US and UK
  publishing; other markets, older books and other languages are not represented.
- **Shortcuts.** Publisher collections that share a layout can act as shortcuts; their influence was not measured.
- **Catalog images only.** Trained on clean, flat cover images; phone photos of books will likely perform worse.

## Out-of-scope use

Do not use these models to make decisions about books or authors without human review (shelving, acquisitions,
content moderation or recommendations shown as fact), to infer a book's content or quality, or for commercial
purposes: the weights were trained on copyrighted cover images and are released for **non-commercial research and
education** only (CC BY-NC 4.0).

## Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State University
of Southwest Bahia (UESB), Brazil. Final project of the *Advanced Topics in Intelligent Systems* course, 2026,
supervised by Prof. Charles Abreu Santana.

## AI-assisted development

We built this project by orchestrating AI coding agents. The authors applied the concepts from the course to design
the data pipeline, the three model families and the experiments, directed the agents through the implementation,
and reviewed and validated every step: data audits, leakage checks, metrics and the final results.

## Citation

```bibtex
@misc{santos2026judging,
  title        = {Judging a Book by Its Cover: Literary Genre Classification from Cover Images with
                  Hand-Crafted Features, a Custom CNN and Transfer Learning},
  author       = {Santos, Amanda Oliveira da Paz and Prates, Ana Clara Veiga and
                  Sodr{\'e}, Iury Ramos and Costa, Luan Alves L{\'e}lis},
  year         = {2026},
  howpublished = {\url{https://github.com/AmandaPazz/book-cover-genre-classification}},
  note         = {Final project, Advanced Topics in Intelligent Systems, State University of Southwest Bahia (UESB)}
}
```
