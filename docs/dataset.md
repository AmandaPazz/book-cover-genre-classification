# Dataset

Figures from the real run of the data pipeline, for the report.

## Collection

- Source: Open Library (see `data_sources.md`).
- Books first published from 2000 to 2026, English editions with a cover.
- 10 search classes with 2,100 raw records each. comics_graphic_novels and horror were then re-collected with 4,500 raw records each, to get enough single-label books.
- 22,286 unique works after consolidation (step 2).

## Labels per work

Number of genres per work over the 9 target genres (non_fiction excluded), measured on the first collection (17,819 works):

| Genres per work | Works |
|---:|---:|
| 0 | 913 |
| 1 | 11,198 |
| 2 | 4,553 |
| 3 | 959 |
| 4 | 173 |
| 5 | 23 |

Most frequent genre pairs among works with two genres:

| Pair | Works |
|---|---:|
| memoir_biography + history | 618 |
| fantasy + comics_graphic_novels | 437 |
| fantasy + science_fiction | 318 |
| science_fiction + comics_graphic_novels | 301 |
| horror + thriller_mystery | 236 |

## Single-label selection

Works with exactly one of the 9 genres, capped at 1,100 per genre with a seeded sample (step 2b): 9,900 works.

## Cleaning

9,900 covers in, 9,406 clean (step 4). 494 discarded:

| Reason | Covers |
|---|---:|
| low_resolution | 375 |
| invalid_aspect_ratio | 53 |
| duplicate_visual_phash | 25 |
| monochrome_placeholder | 21 |
| low_variance_placeholder | 13 |
| duplicate_exact_md5 | 5 |
| missing_raw_image | 2 |

## Final dataset

9,234 covers, balanced at 1,026 per genre (step 5). Split per genre: 718 train, 154 validation, 154 test (70/15/15), grouped by author.

## Distribution

The finished dataset (`processed/` and `images/clean/`, paths relative to the data dir) is also stored as one zip, `tasi_images_clean.zip`, shared on Google Drive. The modeling notebooks load it by default. It is rebuilt at the end of `run_pipeline_colab.ipynb`. The images are never committed to git.
