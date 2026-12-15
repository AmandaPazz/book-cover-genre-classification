---
title: Judging a Book by Its Cover
emoji: 📚
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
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

Guess the genre of a mystery book from the test set, then see what the three models of the project think, or
upload a cover of your own. The models run entirely in your browser (ONNX Runtime Web), so nothing is uploaded and
the demo never sleeps.

| Model | Validation macro-F1 |
|---|---:|
| [Hand-crafted features (HSV, LBP, HOG) + logistic regression](https://huggingface.co/judging-book-covers/book-cover-genre-linear) | 0.298 |
| [Custom CNN trained from scratch](https://huggingface.co/judging-book-covers/book-cover-genre-cnn) | 0.401 |
| [ResNet18 fine-tuned from ImageNet](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) (selected; test macro-F1 0.447) | 0.450 |

ResNet18 also shows a Grad-CAM map of the regions that drove its prediction. The browser reproduces the Python
pipeline exactly: Pillow's resize, the scikit-image features and the network outputs match to within 1e-6.

- Dataset: [judging-book-covers/book-covers-by-genre](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre)
- Code: [github.com/AmandaPazz/book-cover-genre-classification](https://github.com/AmandaPazz/book-cover-genre-classification)
- Kaggle: [notebook](https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover) and [dataset](https://www.kaggle.com/datasets/amandapaz/book-covers-by-genre-9-genres-9-2k-books)
