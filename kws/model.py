"""Conformer with explicit streaming state, plus a small CNN baseline.

Offline and streaming inference share one code path: offline is a single chunk
with empty state, streaming feeds the returned state back in with the next chunk.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .features import N_MELS

SUB = 4  # mel frames per encoder frame (two stride-2 convolutions)


class Subsample(nn.Module):
    """Causal stride-2 conv: output j sees inputs 2j-1, 2j, 2j+1, so one frame is cached."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, 3, stride=2)

    def forward(self, x, cache):
        if cache is None:
            cache = x.new_zeros(x.shape[0], 1, x.shape[2])
        x = torch.cat([cache, x], 1)
        return F.silu(self.conv(x.transpose(1, 2))).transpose(1, 2), x[:, -1:]


class FeedForward(nn.Sequential):
    def __init__(self, d, drop):
        super().__init__(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(drop),
                         nn.Linear(4 * d, d), nn.Dropout(drop))


class Attention(nn.Module):
    """Self-attention with a learned relative-position bias per head.

    Causal: frame i attends to j with 0 <= i - j <= left, so `left` past keys and
    values are the whole state. Non-causal: every frame attends to every frame.
    """

    def __init__(self, d, heads, left, causal, drop):
        super().__init__()
        self.h, self.left, self.causal = heads, left, causal
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, left + 1 if causal else 2 * left + 1))
        self.drop = nn.Dropout(drop)

    def forward(self, x, cache):
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        past = k.shape[2] - T
        offset = torch.arange(past, past + T)[:, None] - torch.arange(past + T)[None]
        score = q @ k.transpose(-1, -2) / (d // self.h) ** 0.5
        if self.causal:
            score = score + self.bias[:, offset.clamp(0, self.left)]
            score = score.masked_fill((offset < 0) | (offset > self.left), float("-inf"))
        else:
            score = score + self.bias[:, offset.clamp(-self.left, self.left) + self.left]
        y = (self.drop(score.softmax(-1)) @ v).transpose(1, 2).reshape(B, T, d)
        keep = max(0, k.shape[2] - self.left)
        return self.drop(self.out(y)), (k[:, :, keep:], v[:, :, keep:])


class ConvModule(nn.Module):
    """Pointwise GLU, depthwise conv, pointwise. LayerNorm replaces BatchNorm so no
    statistic ever pools over time."""

    def __init__(self, d, kernel, causal, drop):
        super().__init__()
        self.kernel, self.causal = kernel, causal
        self.norm, self.mid = nn.LayerNorm(d), nn.LayerNorm(d)
        self.expand, self.project = nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.depth = nn.Conv1d(d, d, kernel, groups=d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, cache):
        x = F.glu(self.expand(self.norm(x)))
        if self.causal:
            if cache is None:
                cache = x.new_zeros(x.shape[0], self.kernel - 1, x.shape[2])
            x = torch.cat([cache, x], 1)
            cache = x[:, x.shape[1] - (self.kernel - 1):]
        else:
            x = F.pad(x, (0, 0, self.kernel // 2, self.kernel // 2))
        y = self.depth(x.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.project(F.silu(self.mid(y)))), cache


class Block(nn.Module):
    def __init__(self, d, heads, left, kernel, causal, drop):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(d, drop), FeedForward(d, drop)
        self.attn = Attention(d, heads, left, causal, drop)
        self.conv = ConvModule(d, kernel, causal, drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, cache):
        attn_cache, conv_cache = (None, None) if cache is None else cache
        x = x + 0.5 * self.ff1(x)
        y, attn_cache = self.attn(x, attn_cache)
        x = x + y
        y, conv_cache = self.conv(x, conv_cache)
        x = x + y
        x = x + 0.5 * self.ff2(x)
        return self.norm(x), (attn_cache, conv_cache)


class Conformer(nn.Module):
    """Returns class logits after every encoder frame, from the mean of the last `pool` frames."""

    def __init__(self, classes=8, d=64, layers=4, heads=4, left=16, kernel=15, pool=25,
                 causal=True, drop=0.1):
        super().__init__()
        self.causal, self.pool = causal, pool
        self.register_buffer("mean", torch.zeros(N_MELS))
        self.register_buffer("std", torch.ones(N_MELS))
        self.sub = nn.ModuleList([Subsample(N_MELS, d), Subsample(d, d)])
        self.blocks = nn.ModuleList(Block(d, heads, left, kernel, causal, drop)
                                    for _ in range(layers))
        self.head = nn.Linear(d, classes)

    def forward(self, feats, state=None):
        """feats (B, T, mels) with T a multiple of SUB when more chunks follow."""
        if state is not None and not self.causal:
            raise ValueError("a non-causal model cannot stream")
        sub, blocks, past = (None, None, None) if state is None else state
        x = (feats - self.mean) / self.std
        new_sub, new_blocks = [], []
        for i, layer in enumerate(self.sub):
            x, c = layer(x, None if sub is None else sub[i])
            new_sub.append(c)
        for i, block in enumerate(self.blocks):
            x, c = block(x, None if blocks is None else blocks[i])
            new_blocks.append(c)
        n_past = 0 if past is None else past.shape[1]
        h = x if past is None else torch.cat([past, x], 1)
        end = torch.arange(n_past, h.shape[1]) + 1
        start = (end - self.pool).clamp(min=0)
        total = F.pad(h.cumsum(1), (0, 0, 1, 0))
        pooled = (total[:, end] - total[:, start]) / (end - start)[:, None]
        past = h[:, max(0, h.shape[1] - (self.pool - 1)):]
        return self.head(pooled), (new_sub, new_blocks, past)


class CNN(nn.Module):
    """Small 2-D convolutional baseline over the whole window; one logit vector per clip."""

    def __init__(self, classes=8, c=32):
        super().__init__()
        self.register_buffer("mean", torch.zeros(N_MELS))
        self.register_buffer("std", torch.ones(N_MELS))
        layers, prev = [], 1
        for width in (c, 2 * c, 2 * c):
            layers += [nn.Conv2d(prev, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                       nn.MaxPool2d(2)]
            prev = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(prev, classes))

    def forward(self, feats, state=None):
        x = self.body(((feats - self.mean) / self.std)[:, None])
        return self.head(x.mean((2, 3)))[:, None], None
