"""Gradio demo: suggest a book's genre from its cover, with a Grad-CAM heatmap."""
import os

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision.models import resnet18

MODEL_REPO = 'judging-book-covers/book-cover-genre-resnet18'
WEIGHTS = os.environ.get('WEIGHTS_PATH') or hf_hub_download(MODEL_REPO, 'resnet18_book_genre.safetensors')
GENRES = ['Fantasy', 'Horror', 'Science fiction', 'Thriller / mystery', 'Romance',
          'Memoir / biography', 'History', 'Comics / graphic novels', 'Self-help / psychology']
SIZE = (160, 240)  # width, height: keeps the 2:3 book ratio
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

with safe_open(WEIGHTS, framework='pt') as f:
    dropout = float(f.metadata().get('dropout', 0.0))
model = resnet18(weights=None)
head = nn.Linear(model.fc.in_features, len(GENRES))
model.fc = nn.Sequential(nn.Dropout(dropout), head) if dropout > 0 else head
model.load_state_dict(load_file(WEIGHTS))
model.eval()


def classify(image):
    if image is None:
        return None, None
    cover = image.convert('RGB').resize(SIZE, Image.BILINEAR)
    x = (torch.from_numpy(np.asarray(cover).copy()).permute(2, 0, 1)[None].float() / 255 - MEAN) / STD

    store = {}

    def hook(_m, _i, out):
        store['act'] = out
        out.register_hook(lambda g: store.__setitem__('grad', g))

    handle = model.layer4.register_forward_hook(hook)
    try:
        logits = model(x)
        probs = torch.softmax(logits, 1)[0]
        logits[0, probs.argmax()].backward()
    finally:
        handle.remove()

    cam = torch.relu((store['grad'].mean((2, 3), keepdim=True) * store['act']).sum(1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=(SIZE[1], SIZE[0]), mode='bilinear', align_corners=False)[0, 0]
    cam = ((cam - cam.min()) / (cam.max() - cam.min()).clamp(min=1e-8)).detach().numpy()
    heat = np.stack([cam, np.zeros_like(cam), 1 - cam], axis=-1) * 255  # red = what drove the prediction
    overlay = (0.55 * np.asarray(cover) + 0.45 * heat).astype(np.uint8)
    return {g: float(p) for g, p in zip(GENRES, probs.detach())}, Image.fromarray(overlay)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type='pil', label='Book cover'),
    outputs=[gr.Label(num_top_classes=3, label='Top-3 genres'), gr.Image(label='Grad-CAM: where the model looked')],
    title='Judging a Book by Its Cover',
    description=(
        'Upload a book cover (a flat image works best) and a ResNet18 fine-tuned on 9,234 Open Library covers '
        'suggests its genre among 9 classes. Test set: macro-F1 0.447, accuracy 44.9% (4x chance), top-3 accuracy '
        '74.1%. The model reads no text, so treat the output as a short list of suggestions. '
        'Images you upload are processed in memory and not stored.'
    ),
    article=('[Paper](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) · '
             '[Model](https://huggingface.co/judging-book-covers/book-cover-genre-resnet18) · '
             '[Dataset](https://huggingface.co/datasets/judging-book-covers/book-covers-by-genre) · '
             '[Code](https://github.com/AmandaPazz/book-cover-genre-classification)'),
    flagging_mode='never',
)

if __name__ == '__main__':
    demo.launch()
