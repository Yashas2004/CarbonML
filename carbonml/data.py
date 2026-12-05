"""Datasets held as device-resident uint8 tensors with on-device augmentation.

Keeping the whole (small) dataset on the accelerator removes DataLoader worker
overhead, which otherwise adds noisy, strategy-independent CPU energy to every
measurement. CIFAR-10 is ~150 MB as uint8, which fits on any GPU and in RAM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass
class DataBundle:
    name: str
    x_train: torch.Tensor  # uint8 [N, C, H, W]
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    num_classes: int
    mean: tuple
    std: tuple

    @property
    def in_channels(self) -> int:
        return self.x_train.shape[1]

    def to(self, device: str) -> DataBundle:
        for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
            setattr(self, k, getattr(self, k).to(device))
        return self


def _split_val(x, y, val_size: int, seed: int):
    g = np.random.default_rng(seed)
    idx = g.permutation(len(x))
    v, t = idx[:val_size], idx[val_size:]
    return x[t], y[t], x[v], y[v]


def load_cifar10(root: str = "./data", val_size: int = 5000, seed: int = 0) -> DataBundle:
    from torchvision.datasets import CIFAR10

    tr = CIFAR10(root, train=True, download=True)
    te = CIFAR10(root, train=False, download=True)
    x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(tr.targets, dtype=torch.long)
    xt = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous()
    yt = torch.tensor(te.targets, dtype=torch.long)
    x_tr, y_tr, x_va, y_va = _split_val(x, y, val_size, seed)
    return DataBundle("cifar10", x_tr, y_tr, x_va, y_va, xt, yt, 10, CIFAR10_MEAN, CIFAR10_STD)


def make_synthetic(
    n_train: int = 4000,
    n_val: int = 500,
    n_test: int = 1000,
    num_classes: int = 10,
    size: int = 32,
    noise: float = 0.9,
    seed: int = 0,
) -> DataBundle:
    """Learnable synthetic image task (class prototypes + noise + shifts).

    Used for tests, CI and offline smoke runs. Not a substitute for real data.
    """
    g = torch.Generator().manual_seed(seed)
    protos = 0.5 + 0.25 * torch.randn(num_classes, 3, size // 8, size // 8, generator=g)
    protos = torch.nn.functional.interpolate(protos, size=size, mode="bilinear", align_corners=False)

    def gen(n):
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = protos[y] + noise * torch.randn(n, 3, size, size, generator=g)
        # random per-sample shifts so the task needs some translation invariance
        shifts = torch.randint(-4, 5, (n, 2), generator=g)
        x = torch.stack([torch.roll(xi, (int(a), int(b)), (1, 2)) for xi, (a, b) in zip(x, shifts)])
        x = (x.clamp(0, 1) * 255).to(torch.uint8)
        return x, y

    xs = [gen(n) for n in (n_train, n_val, n_test)]
    return DataBundle(
        "synthetic", *xs[0], *xs[1], *xs[2], num_classes, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
    )


def load_dataset(name: str, root: str = "./data", seed: int = 0, **kw) -> DataBundle:
    name = name.lower()
    if name == "cifar10":
        return load_cifar10(root, seed=seed, **kw)
    if name == "synthetic":
        return make_synthetic(seed=seed, **kw)
    raise ValueError(f"Unknown dataset {name!r} (expected 'cifar10' or 'synthetic')")


class TensorLoader:
    """Minimal fast loader over device tensors.

    * ``fraction`` - use only a (fixed, seeded) subset of the training set
      (the 'dataset size' knob).
    * ``augment`` - random crop (pad 4) + horizontal flip, done on-device.
    """

    def __init__(
        self,
        data: DataBundle,
        batch_size: int,
        split: str = "train",
        fraction: float = 1.0,
        augment: bool = True,
        shuffle: bool = True,
        seed: int = 0,
        channels_last: bool = False,
        resolution: int | None = None,
    ) -> None:
        self.x = getattr(data, f"x_{split}")
        self.y = getattr(data, f"y_{split}")
        n = len(self.x)
        if fraction < 1.0:
            g = torch.Generator().manual_seed(seed + 1234)
            keep = torch.randperm(n, generator=g)[: max(batch_size, int(n * fraction))]
            keep = keep.to(self.x.device)
            self.x, self.y = self.x[keep], self.y[keep]
        self.batch_size = batch_size
        self.augment = augment and split == "train"
        self.shuffle = shuffle and split == "train"
        dev = self.x.device
        self.mean = torch.tensor(data.mean, device=dev).view(1, -1, 1, 1)
        self.std = torch.tensor(data.std, device=dev).view(1, -1, 1, 1)
        self.channels_last = channels_last
        self.resolution = resolution if resolution and resolution != self.x.shape[-1] else None
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def __len__(self) -> int:
        return math.ceil(len(self.x) / self.batch_size)

    @property
    def num_samples(self) -> int:
        return len(self.x)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        flip = torch.rand(b, device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
        pad = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
        # per-sample random 32x32 crop from the padded 40x40 image
        off = torch.randint(0, 9, (2, b), generator=self._gen).to(x.device)
        rows = off[0].view(b, 1) + torch.arange(h, device=x.device).view(1, h)
        cols = off[1].view(b, 1) + torch.arange(w, device=x.device).view(1, w)
        bi = torch.arange(b, device=x.device).view(b, 1, 1)
        out = pad.permute(0, 2, 3, 1)[bi, rows.view(b, h, 1), cols.view(b, 1, w)]  # [b,h,w,c]
        return out.permute(0, 3, 1, 2)

    def __iter__(self):
        n = len(self.x)
        if self.shuffle:
            order = torch.randperm(n, generator=self._gen).to(self.x.device)
        else:
            order = torch.arange(n, device=self.x.device)
        for i in range(0, n, self.batch_size):
            idx = order[i : i + self.batch_size]
            xb = self.x[idx].float().div_(255.0)
            if self.augment:
                xb = self._augment(xb)
            xb = (xb - self.mean) / self.std
            if self.resolution:
                xb = torch.nn.functional.interpolate(
                    xb, size=self.resolution, mode="bilinear", align_corners=False,
                    antialias=xb.device.type != "mps",
                )
            if self.channels_last:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yield xb, self.y[idx]
