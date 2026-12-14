---
license: cc-by-nc-4.0
library_name: scikit-learn
pipeline_tag: image-classification
language:
  - en
tags:
  - image-classification
  - book-covers
  - literary-genre
  - hand-crafted-features
  - logistic-regression
  - hog
  - lbp
datasets:
  - judging-book-covers/book-covers-by-genre
metrics:
  - f1
  - accuracy
model-index:
  - name: book-cover-genre-linear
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
            value: 0.298
          - type: accuracy
            name: Accuracy
            value: 0.301
---

# Book Cover Genre Classifier: Hand-Crafted Features + Logistic Regression

The classical, interpretable baseline of the project. Each cover becomes a vector of **594 hand-crafted features**
describing color, texture and gradients, and a multinomial logistic regression predicts one of 9 literary genres:
fantasy, horror, science fiction, thriller/mystery, romance, memoir/biography, history, comics/graphic novels and
self-help/psychology.

📄 **Paper:** [PDF](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) ·
🖥️ **Demo:** [Space](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) ·
🗂️ **Dataset:** [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) ·
💻 **Code:** [GitHub](https://github.com/AmandaPazz/book-cover-genre-classification)

## Results (validation, 1,386 covers)

| Model | Macro-F1 | Accuracy |
|---|---:|---:|
| **Hand-crafted features + logistic regression (this model)** | **0.298** | **30.1%** |
| [Custom CNN](https://huggingface.co/judging-book-covers/book-cover-genre-cnn) | 0.401 | 40.2% |
| [ResNet18, fine-tuned](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) | 0.450 | 44.8% |

Chance is 11.1%. This model reaches almost three times chance, but it is limited: histograms discard *where* colors
are, and HOG does not combine shape with color. The ResNet18 was selected on validation, so this model was not
evaluated on the test set.

## Features (computed on 100×150 px covers)

| Block | Size | Description |
|---|---:|---|
| HSV histograms | 32 | hue 16 bins, saturation 8, value 8; each normalized to sum 1 |
| Color statistics | 12 | mean and standard deviation of R, G, B, H, S, V |
| LBP histogram | 10 | uniform local binary patterns, P = 8, R = 1 |
| HOG | 540 | grayscale resized to 96×64, 16×16 cells, 2×2 blocks, 9 orientations |

We did not use segmentation or shape features such as Hu moments: a cover fills the whole frame, so there is no
object on a background to isolate.

## Training

Features standardized with the training-set mean and standard deviation, then a multinomial logistic regression
(L2 penalty, up to 5,000 iterations). Grid search over `C ∈ {0.001, 0.01, 0.1, 1, 10}` on validation macro-F1;
best `C = 0.01` (the worst value scored 0.267). Trained on the 6,462 training covers of the author-grouped split.

## Files

`linear_book_genre.safetensors` holds the scaler (`scaler_mean`, `scaler_scale`) and the classifier (`coef`,
`intercept`) as plain arrays instead of a pickle. The probabilities they produce match the original scikit-learn
pipeline exactly.

## Usage

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from book_models import GENRES, LinearModel  # book_models.py from the demo Space

model = LinearModel(hf_hub_download('judging-book-covers/book-cover-genre-linear', 'linear_book_genre.safetensors'))
probs = model.predict(Image.open('cover.jpg'))
print(sorted(zip(GENRES, probs.round(3)), key=lambda x: -x[1])[:3])
```

The feature extraction code is in [`book_models.py`](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover/blob/main/book_models.py).

## Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State University
of Southwest Bahia (UESB), Brazil. Final project of the *Advanced Topics in Intelligent Systems* course, 2026.
