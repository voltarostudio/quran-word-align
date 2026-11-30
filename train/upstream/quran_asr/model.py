"""
Conformer-CTC acoustic model.

Input: 80-dim log-mel features [N, T, 80] and their lengths; output: CTC log-probabilities over
the letter vocabulary at 4x lower frame rate (40 ms), and the output lengths. This is exactly the
interface sherpa-onnx expects from a "zipformer CTC" model, so the exported ONNX runs on the
phone unchanged. Feature normalization (global mean/std) is part of the model.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvSubsampling(nn.Module):
    """Two stride-2 convolutions: 4x fewer frames."""

    def __init__(self, d_model, channels=256, feat_dim=80):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.SiLU(),
        )
        freq = ((feat_dim - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * freq, d_model)

    @staticmethod
    def output_lengths(lengths):
        return ((lengths - 3) // 2 + 1 - 3) // 2 + 1

    def forward(self, x):  # [N, T, F]
        x = self.conv(x.unsqueeze(1))  # [N, C, T', F']
        n, c, t, f = x.shape
        return self.out(x.permute(0, 2, 1, 3).reshape(n, t, c * f))


def rotary(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    """
    Multi-head self-attention with rotary position encoding.

    Training uses PyTorch's fused attention (memory grows linearly with clip length, so ayahs of
    several minutes fit on the GPU); the ONNX export uses the plain formula (same math).
    """

    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.fused = True

    def forward(self, x, pad_mask, cos, sin):
        n, t, d = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        if self.fused:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=~pad_mask[:, None, None, :], dropout_p=self.dropout if self.training else 0.0)
            return self.proj(out.transpose(1, 2).reshape(n, t, d))
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(pad_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        attn = F.dropout(attn, self.dropout, self.training)
        out = (attn @ v).transpose(1, 2).reshape(n, t, d)
        return self.proj(out)


class MaskedBatchNorm(nn.BatchNorm1d):
    """
    BatchNorm over channels, as in the original Conformer: each channel's mean over all frames of
    the batch is removed, so what is the same in every frame can't build up and drown out what
    changes from frame to frame (the audio). With LayerNorm here instead, the network could settle
    into giving every frame the same representation and predict the same letters for every clip.
    Only real frames count towards the statistics (padding would bias them).
    """

    def forward(self, x, keep):  # x [N, T, C], keep [N, T, 1]
        xf = x.float()
        if self.training:
            n = keep.sum().clamp(min=2)
            mean = (xf * keep).sum((0, 1)) / n
            var = ((xf - mean) ** 2 * keep).sum((0, 1)) / n
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * n / (n - 1), self.momentum)
                self.num_batches_tracked += 1
        else:
            mean, var = self.running_mean, self.running_var
        return ((xf - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias).to(x.dtype)


class ConvModule(nn.Module):
    def __init__(self, d_model, kernel, dropout):
        super().__init__()
        self.pointwise1 = nn.Linear(d_model, 2 * d_model)
        self.depthwise = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.norm = MaskedBatchNorm(d_model)
        self.pointwise2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, keep):
        x = F.glu(self.pointwise1(x), dim=-1) * keep  # padding must not leak through the conv
        x = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
        x = self.pointwise2(F.silu(self.norm(x, keep)))
        return self.dropout(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model * mult), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d_model * mult, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConformerBlock(nn.Module):
    def __init__(self, d_model, heads, ff_mult, kernel, dropout):
        super().__init__()
        self.ff1 = FeedForward(d_model, ff_mult, dropout)
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = Attention(d_model, heads, dropout)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv = ConvModule(d_model, kernel, dropout)
        self.ff2 = FeedForward(d_model, ff_mult, dropout)
        self.norm_out = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask, keep, cos, sin):
        x = x + 0.5 * self.ff1(x)
        x = x + self.drop(self.attn(self.norm_attn(x), pad_mask, cos, sin))
        x = x + self.conv(self.norm_conv(x), keep)
        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


class QuranCTC(nn.Module):
    def __init__(self, vocab_size, d_model=256, num_layers=12, num_heads=4, ff_mult=4,
                 conv_kernel=31, dropout=0.1, subsampling_channels=256, feat_dim=80):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.subsample = ConvSubsampling(d_model, subsampling_channels, feat_dim)
        # The subsampled frames share a large common part (same in every frame); removing each
        # channel's mean over the batch's frames keeps the frame-to-frame detail (the audio) from
        # being a small ripple on top of it, which otherwise lets training settle into ignoring it.
        self.input_norm = MaskedBatchNorm(d_model)
        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, num_heads, ff_mult, conv_kernel, dropout) for _ in range(num_layers)
        )
        self.head = nn.Linear(d_model, vocab_size)
        self.head_dim = d_model // num_heads
        self.dropout = nn.Dropout(dropout)

    def _rotary_tables(self, t, device, dtype):
        inv = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        angles = torch.arange(t, device=device, dtype=torch.float32)[:, None] * inv[None, :]
        return angles.cos().to(dtype), angles.sin().to(dtype)

    def forward(self, x, x_lens, intermediate=()):
        """x: [N, T, 80] log-mel; x_lens: [N] int64. Returns (log_probs [N, T', V], lens [N])."""
        x = (x - self.feat_mean) / self.feat_std
        x = self.subsample(x)
        lens = ConvSubsampling.output_lengths(x_lens)
        t = x.shape[1]
        pad_mask = torch.arange(t, device=x.device)[None, :] >= lens[:, None]
        keep = (~pad_mask).unsqueeze(-1).to(x.dtype)
        x = self.dropout(self.input_norm(x, keep))
        cos, sin = self._rotary_tables(t, x.device, x.dtype)
        inter = []
        for k, block in enumerate(self.blocks, 1):
            x = block(x, pad_mask, keep, cos, sin)
            if k in intermediate:
                inter.append(F.log_softmax(self.head(x).float(), dim=-1))
        out = F.log_softmax(self.head(x).float(), dim=-1)
        return (out, lens, inter) if intermediate else (out, lens)


def use_plain_attention(model):
    """For ONNX export: the explicit attention formula instead of the fused kernel."""
    for m in model.modules():
        if isinstance(m, Attention):
            m.fused = False
    return model


def build(cfg_model, vocab_size):
    return QuranCTC(
        vocab_size,
        d_model=cfg_model.d_model,
        num_layers=cfg_model.num_layers,
        num_heads=cfg_model.num_heads,
        ff_mult=cfg_model.ff_mult,
        conv_kernel=cfg_model.conv_kernel,
        dropout=cfg_model.dropout,
        subsampling_channels=cfg_model.subsampling_channels,
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def greedy_decode(log_probs, lens, blank=0):
    """Best path: argmax per frame, collapse repeats, drop blanks."""
    best = log_probs.argmax(dim=-1).cpu()
    out = []
    for row, n in zip(best, lens.cpu()):
        prev, ids = blank, []
        for tok in row[: int(n)].tolist():
            if tok != prev and tok != blank:
                ids.append(tok)
            prev = tok
        out.append(ids)
    return out
