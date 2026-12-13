"""Build the public release files from the private artifacts.

Usage: python release/make_release.py <dataset_manifest.csv> <outputs/final/model.pt> <out_dir>

Writes:
  book_covers.csv                      metadata, labels and splits (no images)
  {train,validation,test}.csv          same rows, one file per split (Hugging Face viewer)
  resnet18_book_genre.safetensors      final weights, dropout rate in the metadata
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import save_file

COLUMNS = {  # manifest column -> public column
    'work_key': 'work_key',
    'cover_i': 'cover_id',
    'title': 'title',
    'primary_author_name': 'author_name',
    'primary_author_key': 'author_key',
    'first_publish_year': 'first_publish_year',
    'label': 'genre',
    'split': 'split',
    'split_group_id': 'author_group',
    'width': 'width',
    'height': 'height',
    'md5': 'md5',
    'phash_hex': 'phash',
}
COVER_URL = 'https://covers.openlibrary.org/b/id/{}-L.jpg'


def build_table(manifest: pd.DataFrame) -> pd.DataFrame:
    table = manifest[[c for c in COLUMNS if c in manifest.columns]].rename(columns=COLUMNS)
    table['cover_id'] = table['cover_id'].astype(int)
    table.insert(2, 'cover_url', table['cover_id'].map(COVER_URL.format))
    return table.sort_values(['split', 'work_key']).reset_index(drop=True)


def main(manifest_path: str, weights_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = build_table(pd.read_csv(manifest_path))
    counts = table.groupby(['split', 'genre']).size().unstack()
    assert len(table) == 9234 and table['work_key'].is_unique, (len(table), counts)
    table.to_csv(out / 'book_covers.csv', index=False)
    for split, name in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
        table[table['split'] == split].drop(columns=['split']).to_csv(out / f'{name}.csv', index=False)

    ckpt = torch.load(weights_path, map_location='cpu')
    dropout = float(ckpt.get('dropout', 0.0))
    assert dropout > 0, 'these are not the final weights (outputs/final/model.pt has dropout 0.3)'
    state = {k: v.contiguous() for k, v in ckpt['state_dict'].items()}
    save_file(state, out / 'resnet18_book_genre.safetensors', metadata={'dropout': str(dropout), 'arch': 'resnet18'})
    print(counts, f'\nwrote {out}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
