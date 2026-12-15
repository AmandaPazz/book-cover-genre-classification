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
  - resnet18
  - transfer-learning
  - grad-cam
datasets:
  - judging-book-covers/book-covers-by-genre
metrics:
  - f1
  - accuracy
model-index:
  - name: book-cover-genre-resnet18
    results:
      - task:
          type: image-classification
          name: Book genre classification from covers (9 classes)
        dataset:
          type: judging-book-covers/book-covers-by-genre
          name: Book Covers by Genre
          split: test
        metrics:
          - type: f1
            name: Macro-F1
            value: 0.4469
          - type: accuracy
            name: Accuracy
            value: 0.4488
          - type: accuracy
            name: Top-3 accuracy
            value: 0.7410
---

# Book Cover Genre Classifier (ResNet18)

A ResNet18 pretrained on ImageNet and fine-tuned to predict a book's **literary genre from its cover alone**, among
9 classes: fantasy, horror, science fiction, thriller/mystery, romance, memoir/biography, history,
comics/graphic novels and self-help/psychology.

📄 **Paper:** [judging-a-book-by-its-cover.pdf](judging-a-book-by-its-cover.pdf) ·
🖥️ **Demo:** [Space](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) ·
🗂️ **Dataset:** [book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) ·
💻 **Code:** [GitHub](https://github.com/AmandaPazz/book-cover-genre-classification)

## Results

Selected on validation macro-F1 and evaluated **once** on a held-out, author-grouped test set (1,386 covers):

| Split | Macro-F1 | Accuracy | Top-3 accuracy |
|---|---:|---:|---:|
| Validation | 0.4498 | 44.81% | 74.53% |
| **Test** | **0.4469** | **44.88%** | **74.10%** |

Chance is 11.1% (top-1) and 33.3% (top-3). For comparison on validation, logistic regression on hand-crafted
features (HSV, LBP, HOG) reached 0.298 macro-F1
([book-cover-genre-linear](https://huggingface.co/judging-book-covers/book-cover-genre-linear)) and a custom CNN
trained from scratch reached 0.401 ([book-cover-genre-cnn](https://huggingface.co/judging-book-covers/book-cover-genre-cnn)).

Per-genre test F1 ranges from 0.62 (comics) and 0.53 (self-help) down to 0.36 (history) and 0.35 (fantasy). Errors
concentrate between genres that share visual conventions (horror ↔ fantasy, history → self-help) and usually come
with low confidence: 53% of the errors have the true genre ranked second or third.

## Usage

```python
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.models import resnet18

GENRES = ['fantasy', 'horror', 'science_fiction', 'thriller_mystery', 'romance',
          'memoir_biography', 'history', 'comics_graphic_novels', 'self_help_psychology']

model = resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, len(GENRES)))
weights = hf_hub_download('judging-book-covers/book-cover-genre-resnet18', 'resnet18_book_genre.safetensors')
model.load_state_dict(load_file(weights))
model.eval()

cover = Image.open('cover.jpg').convert('RGB').resize((160, 240), Image.BILINEAR)  # width x height
x = torch.from_numpy(np.asarray(cover).copy()).permute(2, 0, 1)[None].float() / 255
x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]
top3 = probs.topk(3)
print([(GENRES[i], round(p.item(), 3)) for p, i in zip(top3.values, top3.indices)])
```

`resnet18_book_genre.onnx` is the same network for ONNX Runtime, with ImageNet normalization built in (input:
1×3×240×160 RGB in [0, 1]). It returns the probabilities and the class activation maps (9×8×5) used for the Grad-CAM
in the browser demo: with global average pooling and a linear head, Grad-CAM equals CAM up to a positive scale.

## Training

- **Data:** 6,462 training covers (718 per genre) from the
  [Book Covers by Genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) dataset. The
  split is grouped by author, and exact and near-duplicate covers were removed before splitting.
- **Input:** 160×240 px (the book's 2:3 aspect ratio), normalized with ImageNet statistics.
- **Phase 1:** classifier head only, backbone frozen, up to 12 epochs, lr 1e-3.
- **Phase 2:** fine-tune `layer3` + `layer4` + head with AdamW (lr 1e-4, weight decay 1e-2) and a cosine schedule,
  up to 20 epochs, batch size 64, frozen BatchNorm in the fixed blocks.
- **Regularization:** dropout 0.3, label smoothing 0.1, train-only augmentation (shifts, small rotations,
  color jitter, Gaussian blur, cutout; **no horizontal flips**, which would mirror the cover text), early stopping on
  validation macro-F1.
- **Hardware:** Tesla T4 (Google Colab), seed 42. PyTorch 2.14.1, torchvision 0.29.1.

## Intended use and limitations

Intended for research and education: suggesting a short list of candidate genres, supporting cataloging, or
studying which visual conventions signal genre. It is **not** a reliable single-answer classifier.

- Labels come from crowd-sourced Open Library subjects and are noisy. A third of real books belong to more than one
  genre, but the model is trained single-label.
- The model reads no text, so it cannot use the title.
- Trained on clean catalog images of English-language books from 2000–2026; phone photos and other markets will
  likely perform worse.
- Publisher collections that share a layout can act as shortcuts.

The weights were trained on copyrighted cover images and are released for non-commercial use (CC BY-NC 4.0).

## Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State University
of Southwest Bahia (UESB), Brazil. Final project of the *Advanced Topics in Intelligent Systems* course, 2026.
