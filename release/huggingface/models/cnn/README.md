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

A convolutional network **trained from scratch** to predict a book's literary genre from its cover, among 9 classes:
fantasy, horror, science fiction, thriller/mystery, romance, memoir/biography, history, comics/graphic novels and
self-help/psychology. It is the second of the three model families compared in the project.

📄 **Paper:** [PDF](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) ·
🖥️ **Demo:** [Space](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) ·
🗂️ **Dataset:** [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) ·
💻 **Code:** [GitHub](https://github.com/AmandaPazz/book-cover-genre-classification)

## Results (validation, 1,386 covers)

| Model | Macro-F1 | Accuracy | Top-3 accuracy |
|---|---:|---:|---:|
| [Hand-crafted features + logistic regression](https://huggingface.co/judging-book-covers/book-cover-genre-linear) | 0.298 | 30.1% | – |
| **Custom CNN (this model)** | **0.401** | **40.2%** | **68.9%** |
| [ResNet18, fine-tuned](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) | 0.450 | 44.8% | 74.5% |

Chance is 11.1% (top-1) and 33.3% (top-3). The ResNet18 was selected on validation, so this model was not evaluated
on the test set.

## Architecture

Four convolutional stages with 32, 64, 128 and 256 filters. Each stage has two 3×3 convolutions, each followed by
BatchNorm and ReLU, then 2×2 max pooling (8 convolutions in total). Adaptive average pooling to 2×2 follows, then a
dense head: 1,024 → 256 → dropout 0.35 → 9. **1.44 million parameters.** Input: 100×150 px RGB, standardized with
the training-set channel mean and standard deviation, which are stored in the weights file as `input_mean` and
`input_std`.

## Training

- 6,462 training covers (718 per genre), author-grouped split; deduplicated before splitting.
- Cross-entropy with label smoothing 0.05, AdamW (lr 1e-3), cosine schedule, batch size 64.
- Up to 55 epochs with early stopping (patience 12) on validation macro-F1; best epoch 43.
- Train-only augmentation: shifts and brightness/contrast jitter, **no horizontal flips** (they would mirror the
  cover text).
- Tesla T4 (Google Colab), seed 42.

### How we got here

| Version | Change | Validation macro-F1 |
|---|---|---:|
| v1 | SGD, no BatchNorm, 13,824-value flatten (3.5M parameters in the first dense layer): fast overfitting | 0.321* |
| v2 | BatchNorm and adaptive pooling, SGD: overfitting under control, performance stalled | 0.312 |
| v2b | AdamW, label smoothing and strong augmentation, one convolution per stage: too little capacity | 0.359 |
| **Final** | Two convolutions per stage (VGG-lite), AdamW, basic augmentation | **0.401** |

\* Preliminary run, not re-run under the final protocol.

## Usage

The architecture code is in `book_models.py`, in this repository. `cnn_book_genre.onnx` is the same network with the
input normalization built in (input: 1×3×150×100 RGB in [0, 1]); the browser demo runs it with ONNX Runtime Web.

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from book_models import GENRES, CNNModel  # book_models.py from this repository

model = CNNModel(hf_hub_download('judging-book-covers/book-cover-genre-cnn', 'cnn_book_genre.safetensors'))
probs = model.predict(Image.open('cover.jpg'))
print(sorted(zip(GENRES, probs.round(3)), key=lambda x: -x[1])[:3])
```

## Limitations

Labels come from crowd-sourced Open Library subjects and are noisy, the model reads no text, and it was trained on
clean catalog images of English-language books from 2000–2026. The weights were trained on copyrighted cover images
and are released for non-commercial use (CC BY-NC 4.0).

## Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State University
of Southwest Bahia (UESB), Brazil. Final project of the *Advanced Topics in Intelligent Systems* course, 2026.
