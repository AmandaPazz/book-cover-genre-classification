# Kaggle dataset card: Book Covers by Genre

| Field | Value |
|---|---|
| Title | Book Covers by Genre: 9 Genres, 9.2k Books |
| Subtitle | 9.2k Open Library books, one genre each, author-grouped splits and 3 models |
| License | CC BY-NC-SA 4.0 |
| Tags | Computer Vision, Image Classification, Literature, Books, Deep Learning |
| Cover image | `cover_banner.png` |
| Files | `book_covers.csv`, `linear_book_genre.safetensors`, `cnn_book_genre.safetensors`, `resnet18_book_genre.safetensors`, `judging-a-book-by-its-cover.pdf` |

## Description

Can you tell a book's genre from its cover? This dataset lists **9,234 English-language books**, each labeled with
exactly **one of 9 literary genres** (1,026 per genre), with author-grouped train/validation/test splits, a link to
each cover on Open Library, **three trained baselines** (hand-crafted features, a custom CNN and a fine-tuned
ResNet18) and the accompanying **paper**.

**Cover images are not included.** They are copyrighted by their publishers. Each row has a `cover_url` (Open
Library Covers API, requested by cover id), and the companion notebook downloads only the covers it needs.

### Files

| File | Content |
|---|---|
| `book_covers.csv` | one row per book: metadata, genre, split and cover URL |
| `linear_book_genre.safetensors` | HSV + LBP + HOG features + logistic regression: scaler and classifier arrays (no pickle) |
| `cnn_book_genre.safetensors` | custom CNN (VGG-lite, 1.44M parameters) weights and input mean/std |
| `resnet18_book_genre.safetensors` | fine-tuned ResNet18 weights (dropout rate stored in the metadata) |
| `judging-a-book-by-its-cover.pdf` | paper: dataset construction, three model families, error analysis |

### Genres and splits

| Genre | Train | Validation | Test |
|---|---:|---:|---:|
| fantasy | 718 | 154 | 154 |
| horror | 718 | 154 | 154 |
| science_fiction | 718 | 154 | 154 |
| thriller_mystery | 718 | 154 | 154 |
| romance | 718 | 154 | 154 |
| memoir_biography | 718 | 154 | 154 |
| history | 718 | 154 | 154 |
| comics_graphic_novels | 718 | 154 | 154 |
| self_help_psychology | 718 | 154 | 154 |

The split uses iterative stratification grouped by main author, so books by the same author (series, shared visual
identity) never appear in two splits. An audit found zero overlap of works, author ids and image hashes across splits.

### Columns

| Column | Description |
|---|---|
| `work_key` | Open Library work id |
| `cover_id` | Open Library cover id |
| `cover_url` | URL of the large cover image |
| `title` | book title |
| `author_name`, `author_key` | main author and Open Library author id |
| `first_publish_year` | 2000–2026 |
| `genre` | one of the 9 genres |
| `split` | `train`, `val` or `test` |
| `author_group` | group id used for the author-grouped split |
| `width`, `height` | size of the collected cover image (px) |
| `md5`, `phash` | hashes used for exact and near-duplicate removal |

### How it was built

1. **Collection:** 22,286 English-language works first published 2000–2026, queried by subject from the
   [Open Library Search API](https://openlibrary.org/developers/api), keeping only works with a cover.
2. **Labeling:** subjects mapped to genres with positive and negative keyword rules. 32% of works matched more than
   one genre, so only single-genre works were kept (≤ 1,100 per genre): 9,900 books.
3. **Cleaning:** minimum 150×200 px, aspect ratio 0.45–1.25, intensity std ≥ 10 and no single color covering more
   than 95% of the image (removes blank placeholders). Exact (MD5) and near duplicates (pHash, Hamming ≤ 6) were
   merged: 9,406 books.
4. **Balancing:** 1,026 books per genre: 9,234 books.

### Baseline results

Each model was selected on validation macro-F1, and only the winner was evaluated on test, once:

| Model | Val macro-F1 | Test macro-F1 | Test accuracy | Test top-3 |
|---|---:|---:|---:|---:|
| HSV + LBP + HOG features + logistic regression | 0.298 | – | – | – |
| Custom CNN trained from scratch | 0.401 | – | – | – |
| **ResNet18 (ImageNet, fine-tuned)** | **0.450** | **0.447** | **44.9%** | **74.1%** |

Chance is 11.1% (top-1) and 33.3% (top-3). The companion notebook loads the three models, reproduces these numbers
and analyzes the errors with a confusion matrix, confidence and Grad-CAM. Model cards and an in-browser demo are on
Hugging Face.

### Limitations and biases

- Open Library subjects are crowd-sourced and noisy, and the keyword rules that map them to genres can miss or
  mislabel books. Books with more than one of the 9 genres were left out, so the dataset over-represents books with a
  clear-cut genre.
- Coverage is limited to English-language editions first published 2000–2026, with mostly US and UK publishing
  conventions.
- A few covers may have changed or been removed on Open Library since collection.

### Out-of-scope use

The labels describe Open Library subjects, not the books' actual content or quality. Do not use the dataset or the
models to judge books or authors, or for commercial purposes.

### License

- **Book metadata** (titles, authors, years, cover ids) comes from [Open Library](https://openlibrary.org), whose
  catalog is dedicated to the public domain (CC0).
- **Labels, splits, curation and model weights** by the authors: CC BY-NC-SA 4.0.
- **Cover images** are not included and remain the property of their publishers.

### Links

- Code (data pipeline, training, web app): https://github.com/AmandaPazz/book-cover-genre-classification
- Model, dataset and live demo on Hugging Face: https://huggingface.co/judging-book-covers
- Companion notebook: https://www.kaggle.com/code/amandapaz/judging-a-book-by-its-cover

### Authors

Amanda Oliveira da Paz Santos, Ana Clara Veiga Prates, Iury Ramos Sodré and Luan Alves Lélis Costa, State
University of Southwest Bahia (UESB), Brazil. Final project of the *Advanced Topics in Intelligent Systems* course, 2026.

### AI-assisted development

We built this project by orchestrating AI coding agents. The authors applied the concepts from the course to design
the data pipeline, the three model families and the experiments, directed the agents through the implementation,
and reviewed and validated every step: data audits, leakage checks, metrics and the final results.

### Citation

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
