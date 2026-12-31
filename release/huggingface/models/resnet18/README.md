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
            value: 0.741
---

# Book Cover Genre Classifier: ResNet18 (final model)

**Predicts a book's literary genre (9 classes) from its cover image.** A ResNet18 pretrained on ImageNet and fine-tuned
on 6,462 Open Library covers: test macro-F1 **0.447**, accuracy **44.9%** (4× chance) and top-3 accuracy **74.1%**.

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

- **Architecture:** torchvision ResNet18 with ImageNet weights; the classifier is replaced by dropout 0.3 → linear
  layer (512 → 9). 11.2M parameters.
- **Input:** 160×240 px RGB (the book's 2:3 aspect ratio), normalized with ImageNet mean and standard deviation.
- **Phase 1:** classifier head only, backbone frozen, up to 12 epochs, learning rate 1e-3 (0.414 val. macro-F1).
- **Phase 2:** fine-tune `layer3` + `layer4` + head with AdamW (lr 1e-4, weight decay 1e-2), cosine schedule, up to
  20 epochs, batch size 64, BatchNorm frozen in the fixed blocks.
- **Regularization:** label smoothing 0.1 and train-only augmentation (shifts, small rotations, color jitter, Gaussian
  blur, cutout; **no horizontal flips**, which would mirror the cover text); early stopping on validation macro-F1.
- **Why this design:** with ~700 covers per genre, a first run without regularization (224 px, SGD) memorized the
  training set (train loss 0.05). Pretraining plus the regularization above gave the best validation macro-F1.
- **Hardware and reproducibility:** Tesla T4 (Google Colab), seed 42, PyTorch 2.14.1, torchvision 0.29.1.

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

Per-genre test F1 ranges from 0.62 (comics), 0.53 (self-help) and 0.49 (romance) down to 0.36 (history) and 0.35
(fantasy). Errors concentrate between genres that share visual conventions (horror ↔ fantasy, science fiction →
fantasy, history → self-help) and usually come with low confidence: 53% of the errors have the true genre ranked
second or third.

## Usage

Paste into a Python session (`pip install torch torchvision safetensors pillow requests huggingface_hub`).

```python
import io
import numpy as np
import requests
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.models import resnet18

repo = 'judging-book-covers/book-cover-genre-resnet18'
config = requests.get(f'https://huggingface.co/{repo}/resolve/main/config.json', timeout=30).json()
labels = [config['id2label'][str(i)] for i in range(config['num_classes'])]

model = resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, len(labels)))
model.load_state_dict(load_file(hf_hub_download(repo, 'resnet18_book_genre.safetensors')))
model.eval()

# A real test-set book: "Melinda West: Monster Gunslinger" (K. C. Grifant), labeled horror
cover = Image.open(io.BytesIO(requests.get('https://covers.openlibrary.org/b/id/14707811-L.jpg', timeout=30).content))
x = torch.from_numpy(np.asarray(cover.convert('RGB').resize((160, 240), Image.BILINEAR)).copy())
x = x.permute(2, 0, 1)[None].float() / 255
x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]
print([(labels[i], round(p.item(), 3)) for p, i in zip(*probs.topk(3))])
```

## Files

| File | Content |
|---|---|
| `resnet18_book_genre.safetensors` | PyTorch weights (dropout rate in the metadata) |
| `resnet18_book_genre.onnx` | same network for ONNX Runtime, ImageNet normalization built in (input 1×3×240×160 in [0, 1]); returns probabilities and the 9×8×5 class activation maps used for Grad-CAM in the browser demo |
| `config.json` | architecture, input size, normalization and the label map (`id2label`, `label2id`) |
| `judging-a-book-by-its-cover.pdf` | paper describing the dataset, the three model families and the error analysis |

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
