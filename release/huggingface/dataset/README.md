---
license: cc-by-nc-4.0
language:
  - en
task_categories:
  - image-classification
tags:
  - book-covers
  - literary-genre
  - open-library
pretty_name: Book Covers by Genre
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.csv
      - split: validation
        path: validation.csv
      - split: test
        path: test.csv
---

# Book Covers by Genre

**9,234 English-language books**, each labeled with exactly **one of 9 literary genres** (1,026 per genre), with
train/validation/test splits grouped by author. Every row points to its cover on the Open Library Covers API.

📄 **Paper:** [PDF](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) ·
🤖 **Models:** [linear](https://huggingface.co/judging-book-covers/book-cover-genre-linear), [CNN](https://huggingface.co/judging-book-covers/book-cover-genre-cnn), [ResNet18](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) ·
🖥️ **Demo:** [Space](https://huggingface.co/spaces/judging-book-covers/judging-a-book-by-its-cover) ·
💻 **Code:** [GitHub](https://github.com/AmandaPazz/book-cover-genre-classification) ·
📓 **Kaggle:** [notebook](https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover) and [dataset](https://www.kaggle.com/datasets/amandapaz/book-covers-by-genre-9-genres-9-2k-books)

## Images are not included

Cover art is copyrighted by the publishers, so this dataset releases **metadata, labels and splits only**. Each row
has a `cover_url` (Open Library Covers API, requested by cover id). Download only what you need, with a few threads
at most:

```python
import requests
from datasets import load_dataset

test = load_dataset('judging-book-covers/book-covers-by-genre', split='test')
row = test[0]
image_bytes = requests.get(row['cover_url'] + '?default=false', timeout=30).content
```

A small number of covers may have changed or been removed on Open Library since collection.

## Genres

fantasy · horror · science_fiction · thriller_mystery · romance · memoir_biography · history ·
comics_graphic_novels · self_help_psychology

## Splits

| Split | Books | Per genre |
|---|---:|---:|
| train | 6,462 | 718 |
| validation | 1,386 | 154 |
| test | 1,386 | 154 |

The split was made with iterative stratification grouped by main author, so books by the same author (series,
shared visual identity) never appear in two splits. An audit found zero overlap of works, author ids and image
hashes across splits.

## Columns

| Column | Description |
|---|---|
| `work_key` | Open Library work id |
| `cover_id` | Open Library cover id |
| `cover_url` | URL of the large cover image |
| `title` | book title |
| `author_name`, `author_key` | main author and Open Library author id |
| `first_publish_year` | 2000–2026 |
| `genre` | one of the 9 genres |
| `author_group` | group id used for the author-grouped split |
| `width`, `height` | size of the collected cover image (px) |
| `md5`, `phash` | hashes used for exact and near-duplicate removal |

## Construction

1. **Collection:** 22,286 English-language works first published 2000–2026, queried by subject from the Open
   Library Search API, keeping only works with a cover.
2. **Labeling:** subjects mapped to genres with positive and negative keyword rules (for example,
   *historical fiction* does not count as history). 32% of works matched more than one genre, so only single-genre
   works were kept (≤ 1,100 per genre): 9,900 books.
3. **Cleaning:** minimum 150×200 px, aspect ratio 0.45–1.25, intensity std ≥ 10 and no single color covering more
   than 95% of the image (removes blank placeholders). Exact (MD5) and near duplicates (pHash, Hamming ≤ 6) were
   merged: 9,406 books.
4. **Balancing:** 1,026 books per genre: 9,234 books.

## Baseline results (test)

| Model | Macro-F1 | Accuracy | Top-3 |
|---|---:|---:|---:|
| ResNet18, ImageNet-pretrained, fine-tuned | 0.447 | 44.9% | 74.1% |

Validation macro-F1: hand-crafted features + logistic regression 0.298, custom CNN 0.401, ResNet18 0.450.

## Limitations and biases

- Open Library subjects are crowd-sourced and noisy, and the keyword rules that map them to genres can miss or
  mislabel books. A third of the collected books had more than one of the 9 genres and were left out, so the
  dataset over-represents books with a clear-cut genre.
- Coverage is limited to English-language editions first published 2000–2026, with the visual conventions of mostly
  US and UK publishing.
- A few covers may have changed or been removed on Open Library since collection.

## Out-of-scope use

The labels describe Open Library subjects, not the books' actual content or quality. Do not use the dataset to judge
books or authors, and do not use it commercially: cover images remain the publishers' property.

## License

- **Book metadata** (titles, authors, years, subjects, cover ids) comes from [Open Library](https://openlibrary.org),
  whose catalog is dedicated to the public domain (CC0).
- **Labels, splits and curation** by the authors: CC BY-NC 4.0.
- **Cover images** are not included and remain the property of their publishers.

## Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State University
of Southwest Bahia (UESB), Brazil, 2026.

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
