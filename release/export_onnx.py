"""Export the CNN and ResNet18 to ONNX for the in-browser demo, with input normalization built in.

Usage: python release/export_onnx.py <dir with the .safetensors files from make_release.py> <output_dir>
"""
import sys
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent / 'huggingface' / 'python'))
from book_models import CNNModel, ResNetModel

PUB, OUT = sys.argv[1], sys.argv[2]


class ResNetExport(nn.Module):
    """Input: (1, 3, 240, 160) RGB in [0, 1]. Outputs: probabilities (1, 9) and class activation maps (1, 9, 8, 5).

    For a ResNet (global average pooling + linear head), Grad-CAM equals CAM up to a positive scale, so the
    maps computed here match the Grad-CAM shown in the Python demo after min-max normalization.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        fc = net.fc[-1] if isinstance(net.fc, nn.Sequential) else net.fc
        self.register_buffer('w', fc.weight.detach().clone())

    def forward(self, x):
        n = self.net
        x = (x - self.mean) / self.std
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        feats = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        logits = n.fc(torch.flatten(n.avgpool(feats), 1))
        cams = torch.einsum('kc,bchw->bkhw', self.w, feats)
        return torch.softmax(logits, 1), cams


class FixedAdaptivePool(nn.Module):
    """AdaptiveAvgPool2d unrolled into fixed slices, for a known input size (ONNX cannot export uneven bins)."""

    def __init__(self, out_hw, in_hw):
        super().__init__()
        self.bins = [[(i * n // o, -(-(i + 1) * n // o)) for i in range(o)] for o, n in zip(out_hw, in_hw)]

    def forward(self, x):
        rows = [torch.cat([x[:, :, r0:r1, c0:c1].mean((2, 3), keepdim=True) for c0, c1 in self.bins[1]], 3)
                for r0, r1 in self.bins[0]]
        return torch.cat(rows, 2)


class CNNExport(nn.Module):
    """Input: (1, 3, 150, 100) RGB in [0, 1]. Output: probabilities (1, 9)."""

    def __init__(self, model):
        super().__init__()
        layers = list(model.net)
        for i, layer in enumerate(layers):
            if isinstance(layer, nn.AdaptiveAvgPool2d):
                with torch.no_grad():
                    in_hw = nn.Sequential(*layers[:i])(torch.zeros(1, 3, 150, 100)).shape[2:]
                pool = FixedAdaptivePool(tuple(layer.output_size), tuple(in_hw))
                layers[i] = pool
        self.net = nn.Sequential(*layers)
        self.register_buffer('mean', model.mean.float())
        self.register_buffer('std', model.std.float())

    def forward(self, x):
        return torch.softmax(self.net((x - self.mean) / self.std), 1)


resnet = ResNetExport(ResNetModel(f'{PUB}/resnet18_book_genre.safetensors').net).eval()
orig_cnn = CNNModel(f'{PUB}/cnn_book_genre.safetensors')
cnn = CNNExport(orig_cnn).eval()
x0 = torch.rand(1, 3, 150, 100)
with torch.no_grad():
    print('unrolled pool vs original', float((cnn(x0) - torch.softmax(orig_cnn.net((x0 - orig_cnn.mean) / orig_cnn.std), 1)).abs().max()))
for name, model, shape, outs in (('resnet18', resnet, (1, 3, 240, 160), ['probs', 'cams']),
                                 ('cnn', cnn, (1, 3, 150, 100), ['probs'])):
    x = torch.rand(*shape)
    path = f'{OUT}/{name}_book_genre.onnx'
    torch.onnx.export(model, (x,), path, input_names=['image'], output_names=outs, opset_version=17, dynamo=False)
    with torch.no_grad():
        ref = model(x)
    ref = ref if isinstance(ref, tuple) else (ref,)
    got = ort.InferenceSession(path).run(None, {'image': x.numpy()})
    print(name, [float(np.abs(r.numpy() - g).max()) for r, g in zip(ref, got)])
