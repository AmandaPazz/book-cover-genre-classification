"""Gradio demo: suggest a book's genre from its cover with the three models of the project."""
import os

import gradio as gr
from huggingface_hub import hf_hub_download
from PIL import Image

from book_models import GENRES, CNNModel, LinearModel, ResNetModel

ORG = 'judging-book-covers'


def weights(repo, filename):
    local = os.environ.get('WEIGHTS_DIR')  # for running the demo offline
    return os.path.join(local, filename) if local else hf_hub_download(f'{ORG}/{repo}', filename)


linear = LinearModel(weights('book-cover-genre-linear', 'linear_book_genre.safetensors'))
cnn = CNNModel(weights('book-cover-genre-cnn', 'cnn_book_genre.safetensors'))
resnet = ResNetModel(weights('book-cover-genre-resnet18', 'resnet18_book_genre.safetensors'))


def as_label(probs):
    return {g: float(p) for g, p in zip(GENRES, probs)}


def classify(image):
    if image is None:
        return None, None, None, None
    probs, overlay = resnet.predict_with_cam(image)
    return as_label(probs), Image.fromarray(overlay), as_label(cnn.predict(image)), as_label(linear.predict(image))


with gr.Blocks(title='Judging a Book by Its Cover') as demo:
    gr.Markdown(
        '# 📚 Judging a Book by Its Cover\n'
        'Upload a book cover (a flat image works best) to see which genre each of our three models suggests, '
        'among 9 classes. All models were trained on 9,234 Open Library covers. They read no text, so treat the '
        'output as a short list of suggestions. Uploaded images are processed in memory and not stored.'
    )
    with gr.Row():
        with gr.Column(scale=1):
            cover = gr.Image(type='pil', label='Book cover', height=360)
            button = gr.Button('Classify', variant='primary')
        with gr.Column(scale=2):
            with gr.Row():
                resnet_out = gr.Label(num_top_classes=3, label='ResNet18, fine-tuned (test macro-F1 0.447)')
                cam_out = gr.Image(label='Grad-CAM: where ResNet18 looked', height=300)
            with gr.Row():
                cnn_out = gr.Label(num_top_classes=3, label='Custom CNN from scratch (val. macro-F1 0.401)')
                linear_out = gr.Label(num_top_classes=3, label='HSV + LBP + HOG + logistic regression (val. macro-F1 0.298)')
    gr.Markdown(
        'ResNet18 was selected on validation and is the only model evaluated on the test set '
        '(macro-F1 0.447, accuracy 44.9%, top-3 accuracy 74.1%; chance is 11.1% and 33.3%). '
        f'[Paper](https://huggingface.co/{ORG}/book-cover-genre-resnet18/blob/main/judging-a-book-by-its-cover.pdf) · '
        f'[Models and dataset](https://huggingface.co/{ORG}) · '
        '[Code](https://github.com/AmandaPazz/book-cover-genre-classification)'
    )
    outputs = [resnet_out, cam_out, cnn_out, linear_out]
    button.click(classify, cover, outputs)
    cover.upload(classify, cover, outputs)

if __name__ == '__main__':
    demo.launch()
