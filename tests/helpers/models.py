"""Toy models shared by several test modules.

Each name is unique across the test suite.
"""
import torch
from torch import nn
from torch.nn import functional as F


# Multi-branch CNNs ----------------------------------------------------------

class CatMergeCNN(nn.Module):
    """Two branches merged via ``torch.cat``."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(16)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(16)
        self.relu2b = nn.ReLU()

        self.conv3 = nn.Conv2d(32, 32, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2a(self.bn2a(self.conv2a(x)))
        xb = self.relu2b(self.bn2b(self.conv2b(x)))
        x = torch.cat([xa, xb], dim=1)
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class AddMergeCNN(nn.Module):
    """Two branches merged via element-wise ``+``."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(32)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(32)
        self.relu2b = nn.ReLU()

        self.conv3 = nn.Conv2d(32, 32, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2a(self.bn2a(self.conv2a(x)))
        xb = self.relu2b(self.bn2b(self.conv2b(x)))
        x = xa + xb
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class FanOutCatCNN(nn.Module):
    """Three independent branches from a shared stem, merged via ``torch.cat``."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(16)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(32, 8, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(8)
        self.relu2b = nn.ReLU()

        self.conv2c = nn.Conv2d(32, 8, 3, padding=1)
        self.bn2c = nn.BatchNorm2d(8)
        self.relu2c = nn.ReLU()

        self.conv3 = nn.Conv2d(32, 32, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2a(self.bn2a(self.conv2a(x)))
        xb = self.relu2b(self.bn2b(self.conv2b(x)))
        xc = self.relu2c(self.bn2c(self.conv2c(x)))
        x = torch.cat([xa, xb, xc], dim=1)
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class FanOutCatSkipCNN(nn.Module):
    """Fan-out with residual skip: stem feeds three branches (cat), then
    the bottleneck output is added to the original stem activation."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(32, 16, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(16)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(32, 8, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(8)
        self.relu2b = nn.ReLU()

        self.conv2c = nn.Conv2d(32, 8, 3, padding=1)
        self.bn2c = nn.BatchNorm2d(8)
        self.relu2c = nn.ReLU()

        self.conv3 = nn.Conv2d(32, 32, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        skip = self.relu1(self.bn1(self.conv1(x)))
        xa = self.relu2a(self.bn2a(self.conv2a(skip)))
        xb = self.relu2b(self.bn2b(self.conv2b(skip)))
        xc = self.relu2c(self.bn2c(self.conv2c(skip)))
        x = torch.cat([xa, xb, xc], dim=1)
        x = self.relu3(self.bn3(self.conv3(x)))
        x = x + skip
        x = self.pool(x).flatten(1)
        return self.fc(x)


class SplitCatCNN(nn.Module):
    """``torch.split`` partitions channels, each chunk processed separately."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2a = nn.Conv2d(16, 16, 3, padding=1)
        self.bn2a = nn.BatchNorm2d(16)
        self.relu2a = nn.ReLU()

        self.conv2b = nn.Conv2d(8, 8, 3, padding=1)
        self.bn2b = nn.BatchNorm2d(8)
        self.relu2b = nn.ReLU()

        self.conv2c = nn.Conv2d(8, 8, 3, padding=1)
        self.bn2c = nn.BatchNorm2d(8)
        self.relu2c = nn.ReLU()

        self.conv3 = nn.Conv2d(32, 32, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        xa, xb, xc = torch.split(x, [16, 8, 8], dim=1)
        xa = self.relu2a(self.bn2a(self.conv2a(xa)))
        xb = self.relu2b(self.bn2b(self.conv2b(xb)))
        xc = self.relu2c(self.bn2c(self.conv2c(xc)))
        x = torch.cat([xa, xb, xc], dim=1)
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


CNN_INPUT = torch.randn(1, 3, 32, 32)
CNN_EXCLUDED = {"fc", "conv1"}


# Addition groups ------------------------------------------------------------

class AdditionBlock(nn.Module):
    def __init__(self, kind='identity'):
        super().__init__()
        self.kind = kind
        out = 8 if kind == 'projection' else 4
        self.f = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, out))
        self.p = nn.Linear(4, out)
        self.norm = nn.LayerNorm(4)
        self.scale = nn.Parameter(torch.full((4,), .5))
        self.gate = nn.Sequential(nn.Linear(4, 4), nn.Sigmoid())

    def forward(self, x):
        if self.kind == 'projection':
            return self.p(x) + self.f(x)
        if self.kind == 'norm':
            return x + self.norm(x)
        if self.kind == 'scale':
            return self.scale * x + self.f(x)
        if self.kind == 'gate':
            return self.gate(x) * x + self.f(x)
        if self.kind == 'weighted':
            return torch.add(input=self.f(x), other=x, alpha=2)
        if self.kind == 'method':
            return x.add(self.f(x))
        if self.kind == 'inplace':
            return self.f(x).add_(x)
        if self.kind == 'functional':
            return x + F.linear(x, self.p.weight, self.p.bias)
        return x + self.f(x)

    def replacement(self, x):
        if self.kind == 'projection':
            return self.p(x)
        if self.kind == 'scale':
            return self.scale * x
        if self.kind == 'gate':
            return self.gate(x) * x
        if self.kind == 'weighted':
            return 2 * x
        return x


class WidthSiblings(nn.Module):
    def __init__(self, before=4, after=8, *, conv=False, side=False, tail=True, post=False):
        super().__init__()
        layer = (lambda a,b: nn.Conv2d(a,b,1)) if conv else nn.Linear
        self.stem = layer(6,before)
        self.f = layer(before,after)
        self.g = layer(before,after)
        self.tail = layer(after,3) if tail else nn.Identity()
        self.post = nn.ReLU() if post else nn.Identity()
        self.side = layer(before,2) if side else None
    def forward(self,x):
        h = self.stem(x)
        y = self.tail(self.post(self.f(h)+self.g(h)))
        return (y,self.side(h)) if self.side is not None else y


class AdditionChain(nn.Module):
    """Three additions in a chain. Each changes the width, so removing one aligns channels."""

    def __init__(self, widths: tuple[int, ...] = (4, 8, 6, 10)):
        super().__init__()
        pairs = list(zip(widths, widths[1:]))
        self.stem = nn.Linear(6, widths[0])
        self.f = nn.ModuleList(nn.Linear(before, after) for before, after in pairs)
        self.g = nn.ModuleList(nn.Linear(before, after) for before, after in pairs)
        self.tail = nn.Linear(widths[-1], 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for f, g in zip(self.f, self.g):
            h = f(h) + g(h)
        return self.tail(h)


class MulTwoBranchModel(nn.Module):
    """Two-branch model merged via ``*``."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.branch_a = nn.Conv2d(16, 16, 1)
        self.branch_b = nn.Conv2d(16, 16, 1)
        self.head = nn.Conv2d(16, 4, 1)

    def forward(self, x):
        s = self.stem(x)
        a = self.branch_a(s)
        b = self.branch_b(s)
        return self.head(a * b)


# Layers that work only in training -------------------------------------------

class DropPath(nn.Module):
    """Stochastic depth as most libraries write it: each row of the batch keeps its branch or loses it."""

    def forward(self, x):
        if not self.training:
            return x
        return x * torch.bernoulli(x.new_full((len(x), *[1] * (x.dim() - 1)), 0.5)) / 0.5


# Attention heads -------------------------------------------------------------

HEAD_INPUT = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(0))


class HeadViews(nn.Module):
    """Q, K and V of 16 channels, each viewed as heads of width 8 (``(..., -1, 8)``) and attended by SDPA.

    It has no output projection, so its output keeps the heads' channels.
    """

    def __init__(self, heads: int = 4):
        super().__init__()
        self.q_proj = nn.Linear(16, heads * 8)
        self.k_proj = nn.Linear(16, heads * 8)
        self.v_proj = nn.Linear(16, heads * 8)

    def forward(self, h):
        b, s = h.size(0), h.size(1)
        q = self.q_proj(h).view(b, s, -1, 8).transpose(1, 2)
        k = self.k_proj(h).view(b, s, -1, 8).transpose(1, 2)
        v = self.v_proj(h).view(b, s, -1, 8).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, -1)


class HeadAttentionBlock(nn.Module):
    """A pre-norm attention residual whose ``o_proj`` maps four heads of 8 channels to 16."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.attn = HeadViews()
        self.o_proj = nn.Linear(32, 16)

    def forward(self, x):
        return x + self.o_proj(self.attn(self.norm(x)))


class SharedOutputAttention(nn.Module):
    """Two head blocks summed into one ``o_proj``, whose cascade reaches both."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.a = HeadViews()
        self.b = HeadViews()
        self.o_proj = nn.Linear(32, 16)

    def forward(self, x):
        h = self.norm(x)
        return x + self.o_proj(self.a(h) + self.b(h))
