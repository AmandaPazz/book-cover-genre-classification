"""Build the public release files from the private project artifacts.

Usage:
    python release/make_release.py <dataset_manifest.csv> <resnet18 model.pt> <custom_cnn model.pt> \
        <features_linear model.joblib> <out_dir>

Inputs are the outputs of the data pipeline (processed/dataset_manifest.csv) and of notebooks 01-04
(outputs/features_linear/model.joblib, outputs/custom_cnn/model.pt, outputs/final/model.pt).

Writes:
  book_covers.csv                      metadata, labels and splits (no images)
  {train,validation,test}.csv          same rows, one file per split (Hugging Face dataset viewer)
  resnet18_book_genre.safetensors      ResNet18 weights; dropout rate in the metadata
  cnn_book_genre.safetensors           custom CNN weights plus input mean/std; architecture flags in the metadata
  linear_book_genre.safetensors        StandardScaler mean/scale and logistic regression coef/intercept
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.modeling.models import build_cnn  # noqa: E402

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


def export_resnet(path: str, out: Path) -> None:
    ckpt = torch.load(path, map_location='cpu')
    dropout = float(ckpt.get('dropout', 0.0))
    assert dropout > 0, 'not the final ResNet18 (outputs/final/model.pt has dropout 0.3)'
    state = {k: v.contiguous() for k, v in ckpt['state_dict'].items()}
    save_file(state, out / 'resnet18_book_genre.safetensors', metadata={'arch': 'resnet18', 'dropout': str(dropout)})


def export_cnn(path: str, out: Path) -> None:
    ckpt = torch.load(path, map_location='cpu')
    flags = {
        'dropout': float(ckpt['dropout']),
        'batch_norm': bool(ckpt.get('batch_norm', False)),
        'adaptive_pool': list(ckpt['adaptive_pool']) if ckpt.get('adaptive_pool') is not None else None,
        'double_conv': bool(ckpt.get('double_conv', False)),
    }
    assert flags['double_conv'] and flags['batch_norm'], f'not the final VGG-lite CNN: {flags}'
    model = build_cnn(dropout=flags['dropout'], batch_norm=flags['batch_norm'],
                      adaptive_pool=tuple(flags['adaptive_pool']) if flags['adaptive_pool'] else None,
                      double_conv=flags['double_conv'])
    model.load_state_dict(ckpt['state_dict'])  # fails loudly if the flags do not match the weights
    state = {k: v.contiguous() for k, v in ckpt['state_dict'].items()}
    state['input_mean'] = torch.as_tensor(ckpt['mean']).reshape(1, 3, 1, 1).float().contiguous()
    state['input_std'] = torch.as_tensor(ckpt['std']).reshape(1, 3, 1, 1).float().contiguous()
    save_file(state, out / 'cnn_book_genre.safetensors', metadata={'arch': 'vgg_lite', 'config': json.dumps(flags)})


def export_linear(path: str, out: Path) -> None:
    pipeline = joblib.load(path)
    scaler, clf = pipeline[0], pipeline[-1]
    assert list(clf.classes_) == list(range(9)), clf.classes_
    arrays = {
        'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
        'coef': clf.coef_, 'intercept': clf.intercept_,
    }
    state = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64)) for k, v in arrays.items()}
    # The exported arrays must reproduce the scikit-learn probabilities exactly.
    x = np.random.default_rng(0).normal(size=(5, scaler.mean_.shape[0]))
    logits = ((x - scaler.mean_) / scaler.scale_) @ clf.coef_.T + clf.intercept_
    probs = np.exp(logits - logits.max(1, keepdims=True))
    assert np.allclose(probs / probs.sum(1, keepdims=True), pipeline.predict_proba(x), atol=1e-8)
    save_file(state, out / 'linear_book_genre.safetensors',
              metadata={'arch': 'standard_scaler+logistic_regression', 'C': str(clf.C)})


def main(manifest_path: str, resnet_path: str, cnn_path: str, linear_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = build_table(pd.read_csv(manifest_path))
    counts = table.groupby(['split', 'genre']).size().unstack()
    assert len(table) == 9234 and table['work_key'].is_unique, (len(table), counts)
    table.to_csv(out / 'book_covers.csv', index=False)
    for split, name in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
        table[table['split'] == split].drop(columns=['split']).to_csv(out / f'{name}.csv', index=False)
    export_resnet(resnet_path, out)
    export_cnn(cnn_path, out)
    export_linear(linear_path, out)
    print(counts, f'\nwrote {out}')


if __name__ == '__main__':
    main(*sys.argv[1:6])
