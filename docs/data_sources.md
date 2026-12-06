# Data sources

The dataset is built from two public Open Library APIs.

| Source | URL | Used for |
|---|---|---|
| Open Library Search API | https://openlibrary.org/search.json | Book metadata: work key, title, authors, publication year, subjects and cover ID |
| Open Library Covers API | https://covers.openlibrary.org | Cover images |

## Cover download rule

Covers are fetched by cover ID only, using the large size and no placeholder:

```
https://covers.openlibrary.org/b/id/{cover_id}-L.jpg?default=false
```

With `default=false` the API returns 404 when a cover does not exist, so missing covers are skipped instead of being saved as blank placeholder images.

## Usage terms

Cover images belong to their publishers. They are used for academic purposes only, as part of a university course project.

Images are never committed to this repository. The data lives outside git (see `data/` in `.gitignore`).
