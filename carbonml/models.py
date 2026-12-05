"""Small image classifiers spanning a range of compute costs.

Every model takes a ``width`` multiplier, so the optimizer can trade model
capacity for energy along a smooth axis as well as across architecture families.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _c(ch: int, width: float) -> int:
    return max(8, int(round(ch * width / 8)) * 8)


class SimpleCNN(nn.Module):
    """3 conv blocks + linear head. Cheapest baseline."""

    def __init__(self, num_classes=10, in_ch=3, width=1.0):
        super().__init__()
        c1, c2, c3 = _c(32, width), _c(64, width), _c(128, width)

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(in_ch, c1), block(c1, c2), block(c2, c3))
        self.head = nn.Linear(c3, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(o)
        self.short = (
            nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
            if stride != 1 or i != o
            else nn.Identity()
        )

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)), inplace=True)
        out = self.b2(self.c2(out))
        return F.relu(out + self.short(x), inplace=True)


class CifarResNet(nn.Module):
    """ResNet-(6n+2) for 32x32 inputs (He et al. 2016). depth 8, 14, 20, 32..."""

    def __init__(self, depth=20, num_classes=10, in_ch=3, width=1.0):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth must be 6n+2"
        n = (depth - 2) // 6
        chans = [_c(16, width), _c(32, width), _c(64, width)]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, chans[0], 3, 1, 1, bias=False), nn.BatchNorm2d(chans[0]), nn.ReLU(True)
        )
        layers, cin = [], chans[0]
        for stage, cout in enumerate(chans):
            for b in range(n):
                layers.append(BasicBlock(cin, cout, 2 if (b == 0 and stage > 0) else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class DWBlock(nn.Module):
    """Depthwise-separable inverted residual (MobileNetV2-style)."""

    def __init__(self, i, o, stride, expand=4):
        super().__init__()
        h = i * expand
        self.use_res = stride == 1 and i == o
        self.net = nn.Sequential(
            nn.Conv2d(i, h, 1, bias=False), nn.BatchNorm2d(h), nn.ReLU6(True),
            nn.Conv2d(h, h, 3, stride, 1, groups=h, bias=False), nn.BatchNorm2d(h), nn.ReLU6(True),
            nn.Conv2d(h, o, 1, bias=False), nn.BatchNorm2d(o),
        )

    def forward(self, x):
        y = self.net(x)
        return x + y if self.use_res else y


class TinyMobileNet(nn.Module):
    def __init__(self, num_classes=10, in_ch=3, width=1.0):
        super().__init__()
        cfg = [(_c(16, width), 1), (_c(24, width), 2), (_c(32, width), 1), (_c(64, width), 2), (_c(96, width), 1)]
        c0 = _c(16, width)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c0, 3, 1, 1, bias=False), nn.BatchNorm2d(c0), nn.ReLU6(True))
        blocks, cin = [], c0
        for cout, s in cfg:
            blocks.append(DWBlock(cin, cout, s))
            cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


ARCHS = {
    "cnn": lambda nc, ic, w: SimpleCNN(nc, ic, w),
    "resnet8": lambda nc, ic, w: CifarResNet(8, nc, ic, w),
    "resnet14": lambda nc, ic, w: CifarResNet(14, nc, ic, w),
    "resnet20": lambda nc, ic, w: CifarResNet(20, nc, ic, w),
    "resnet32": lambda nc, ic, w: CifarResNet(32, nc, ic, w),
    "mobilenet": lambda nc, ic, w: TinyMobileNet(nc, ic, w),
}


def build_model(arch: str, num_classes: int = 10, in_ch: int = 3, width: float = 1.0) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"Unknown arch {arch!r}. Choices: {sorted(ARCHS)}")
    return ARCHS[arch](num_classes, in_ch, width)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def estimate_flops(model: nn.Module, in_shape=(1, 3, 32, 32)) -> int:
    """Forward multiply-accumulates for one sample (conv + linear only)."""
    total = 0

    def conv_hook(m, inp, out):
        nonlocal total
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        total += out.numel() * k

    def lin_hook(m, inp, out):
        nonlocal total
        total += m.in_features * m.out_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(in_shape, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return total
