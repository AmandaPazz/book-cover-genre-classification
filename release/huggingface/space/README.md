---
title: Judging a Book by Its Cover
emoji: 📚
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: "Book genre from its cover: 3 models side by side + Grad-CAM"
models:
  - judging-book-covers/book-cover-genre-resnet18
  - judging-book-covers/book-cover-genre-cnn
  - judging-book-covers/book-cover-genre-linear
datasets:
  - judging-book-covers/book-covers-by-genre
---

# Judging a Book by Its Cover

Upload a book cover and compare the genre suggested by the three models of the project, among 9 classes:

| Model | Validation macro-F1 |
|---|---:|
| [Hand-crafted features (HSV, LBP, HOG) + logistic regression](https://huggingface.co/judging-book-covers/book-cover-genre-linear) | 0.298 |
| [Custom CNN trained from scratch](https://huggingface.co/judging-book-covers/book-cover-genre-cnn) | 0.401 |
| [ResNet18 fine-tuned from ImageNet](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) (selected; test macro-F1 0.447) | 0.450 |

ResNet18 also shows a Grad-CAM heatmap of the regions that drove its prediction.

- Dataset: [judging-book-covers/book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre)
- Code: [github.com/AmandaPazz/book-cover-genre-classification](https://github.com/AmandaPazz/book-cover-genre-classification)
