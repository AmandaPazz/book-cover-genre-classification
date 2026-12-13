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
short_description: Suggest a book's genre from its cover, with Grad-CAM
models:
  - judging-book-covers/book-cover-genre-resnet18
datasets:
  - judging-book-covers/book-covers-by-genre
---

# Judging a Book by Its Cover

Upload a book cover and a ResNet18 fine-tuned on 9,234 Open Library covers suggests its genre among 9 classes,
with a Grad-CAM heatmap of the regions that drove the prediction.

- Model: [judging-book-covers/book-cover-genre-resnet18](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18)
- Dataset: [judging-book-covers/book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre)
- Code: [github.com/AmandaPazz/book-cover-genre-classification](https://github.com/AmandaPazz/book-cover-genre-classification)
