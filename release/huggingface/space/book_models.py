"""The three genre classifiers from the project, loaded from safetensors files.

Mirrors src/modeling/{features,models}.py in the GitHub repository, without the training code.
"""
import json

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize
from torchvision.models import resnet18

GENRES = ['Fantasy', 'Horror', 'Science fiction', 'Thriller / mystery', 'Romance',
          'Memoir / biography', 'History', 'Comics / graphic novels', 'Self-help / psychology']
SMALL = (100, 150)   # width, height for the linear model and the custom CNN
LARGE = (160, 240)   # width, height for ResNet18
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _metadata(path):
    with safe_open(path, framework='pt') as f:
        return f.metadata() or {}


def _as_array(image, size):
    return np.asarray(image.convert('RGB').resize(size, 2)).copy()  # 2 = bilinear


# ---------- hand-crafted features + logistic regression ----------

def extract_features(rgb_u8):
    """594 features: HSV histograms (32), color statistics (12), uniform LBP (10), HOG (540)."""
    rgb = rgb_u8.astype(np.float64) / 255.0
    hsv, gray = rgb2hsv(rgb), rgb2gray(rgb)
    hists = [np.histogram(hsv[..., c], bins=b, range=(0.0, 1.0))[0] for c, b in enumerate((16, 8, 8))]
    hsv_hist = np.concatenate([h / max(h.sum(), 1) for h in hists])
    pixels = np.concatenate([rgb.reshape(-1, 3), hsv.reshape(-1, 3)], axis=1)
    stats = np.concatenate([pixels.mean(0), pixels.std(0)])
    codes = local_binary_pattern((gray * 255).astype(np.uint8), 8, 1, method='uniform')
    lbp = np.bincount(codes.astype(int).ravel(), minlength=10)
    hog_vec = hog(resize(gray, (96, 64), anti_aliasing=True), orientations=9,
                  pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    return np.concatenate([hsv_hist, stats, lbp / max(lbp.sum(), 1), hog_vec]).astype(np.float32)


class LinearModel:
    def __init__(self, path):
        w = {k: v.numpy() for k, v in load_file(path).items()}
        self.mean, self.scale, self.coef, self.intercept = w['scaler_mean'], w['scaler_scale'], w['coef'], w['intercept']

    def predict(self, image):
        x = (extract_features(_as_array(image, SMALL)).astype(np.float64) - self.mean) / self.scale
        logits = self.coef @ x + self.intercept
        p = np.exp(logits - logits.max())
        return p / p.sum()


# ---------- custom CNN (VGG-lite) ----------

def build_cnn(dropout, batch_norm, adaptive_pool, double_conv, n_classes=9, input_shape=(3, 150, 100)):
    layers, in_ch = [], 3
    for out_ch in (32, 64, 128, 256):
        for _ in range(2 if double_conv else 1):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        layers.append(nn.MaxPool2d(2))
    if adaptive_pool:
        layers.append(nn.AdaptiveAvgPool2d(tuple(adaptive_pool)))
    with torch.no_grad():
        n_flat = nn.Sequential(*layers, nn.Flatten())(torch.zeros(1, *input_shape)).shape[1]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(n_flat, 256), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(256, n_classes))


class CNNModel:
    def __init__(self, path):
        cfg = json.loads(_metadata(path)['config'])
        state = load_file(path)
        self.mean, self.std = state.pop('input_mean'), state.pop('input_std')
        self.net = build_cnn(**cfg)
        self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def predict(self, image):
        x = torch.from_numpy(_as_array(image, SMALL)).permute(2, 0, 1)[None].float() / 255
        return torch.softmax(self.net((x - self.mean) / self.std), 1)[0].numpy()


# ---------- ResNet18 with Grad-CAM ----------

class ResNetModel:
    def __init__(self, path):
        dropout = float(_metadata(path).get('dropout', 0.0))
        self.net = resnet18(weights=None)
        head = nn.Linear(self.net.fc.in_features, 9)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), head) if dropout > 0 else head
        self.net.load_state_dict(load_file(path))
        self.net.eval()

    def predict_with_cam(self, image):
        cover = _as_array(image, LARGE)
        x = (torch.from_numpy(cover).permute(2, 0, 1)[None].float() / 255 - IMAGENET_MEAN) / IMAGENET_STD
        store = {}

        def hook(_m, _i, out):
            store['act'] = out
            out.register_hook(lambda g: store.__setitem__('grad', g))

        handle = self.net.layer4.register_forward_hook(hook)
        try:
            logits = self.net(x)
            probs = torch.softmax(logits, 1)[0]
            logits[0, probs.argmax()].backward()
        finally:
            handle.remove()
        cam = torch.relu((store['grad'].mean((2, 3), keepdim=True) * store['act']).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=(LARGE[1], LARGE[0]), mode='bilinear', align_corners=False)[0, 0]
        cam = ((cam - cam.min()) / (cam.max() - cam.min()).clamp(min=1e-8)).detach().numpy()
        heat = np.stack([cam, np.zeros_like(cam), 1 - cam], axis=-1) * 255  # red = regions that drove the prediction
        overlay = (0.55 * cover + 0.45 * heat).astype(np.uint8)
        return probs.detach().numpy(), overlay
