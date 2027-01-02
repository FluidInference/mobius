"""Fixed-window TinyASR Zipformer encoder in (1, C, 1, S) layout for Core ML.

Adapted from FluidInference/mobius models/tts/zipvoice/coreml/ane/layer.py. Additions: causal chunk-wise
convolutions, kernel 15 and 31, key-padding masks, front end, language embedding, multi-rate stacks.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _softplus(x):
    return torch.relu(x) + torch.log1p(torch.exp(-torch.abs(x)))


def swoosh_l(x):
    return _softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return _softplus(x - 1.0) - 0.08 * x - 0.313261687


def conv1x1(linear):
    o, i = linear.weight.shape
    c = nn.Conv2d(i, o, 1, bias=linear.bias is not None)
    c.weight.data = linear.weight.data.reshape(o, i, 1, 1).clone()
    if linear.bias is not None:
        c.bias.data = linear.bias.data.clone()
    return c


class BiasNorm(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer("bias", m.bias.data.reshape(1, -1, 1, 1).clone())
        self.register_buffer("scale", m.log_scale.data.exp().clone())

    def forward(self, x):
        d = x - self.bias
        return x * (torch.rsqrt((d * d).mean(1, keepdim=True)) * self.scale)


class Bypass(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("s", scale.data.reshape(1, -1, 1, 1).clone())

    def forward(self, orig, x):
        return orig + (x - orig) * self.s


class FeedForward(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.a, self.b = conv1x1(m.in_proj), conv1x1(m.out_proj)

    def forward(self, x):
        return self.b(swoosh_l(self.a(x)))


class Attention(nn.Module):
    def __init__(self, m, pos_emb, s, pos_mode):
        super().__init__()
        self.h, self.qd, self.pd, self.s, self.pos_mode = m.num_heads, m.query_head_dim, m.pos_head_dim, s, pos_mode
        self.in_proj = conv1x1(m.in_proj)
        pe = F.linear(pos_emb[0], m.linear_pos.weight).reshape(2 * s - 1, self.h, self.pd).permute(1, 2, 0)
        if pos_mode == "const":
            idx = (s - 1) - torch.arange(s)[:, None] + torch.arange(s)
            self.register_buffer("pos", pe[:, :, idx].contiguous())
        else:
            self.register_buffer("pos", pe.contiguous())

    def forward(self, x, key_bias):
        h, qd, s = self.h, self.qd, self.s
        y = self.in_proj(x)
        q, k = y[:, :h * qd].reshape(h, qd, 1, s), y[:, h * qd:2 * h * qd].reshape(h, qd, 1, s)
        p = y[:, 2 * h * qd:].reshape(h, self.pd, 1, s)
        scores = torch.einsum("hcoq,hcok->hqok", q, k)
        if self.pos_mode == "const":
            pos = (p.permute(0, 1, 3, 2) * self.pos).sum(1, keepdim=True)
        else:  # Transformer-XL relative shift
            r = F.pad(torch.matmul(p[:, :, 0].transpose(1, 2), self.pos), (1, 0))
            pos = r.reshape(h, 2 * s, s)[:, 1:].reshape(h, s, 2 * s - 1)[:, :, :s]
        return (scores + pos.reshape(h, s, 1, s) + key_bias).softmax(-1)


class SelfAttention(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.a, self.b = conv1x1(m.in_proj), conv1x1(m.out_proj)

    def forward(self, x, w):
        h, s = w.shape[0], x.shape[-1]
        v = self.a(x)
        c = v.shape[1]
        return self.b(torch.einsum("hqok,hcok->hcoq", w, v.reshape(h, c // h, 1, s)).reshape(1, c, 1, s))


class NonlinAttention(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.a, self.b, self.n = conv1x1(m.in_proj), conv1x1(m.out_proj), m.hidden_channels

    def forward(self, x, w):
        n, x = self.n, self.a(x)
        v = x[:, n:2 * n] * torch.tanh(x[:, :n])
        return self.b(torch.einsum("bqok,bcok->bcoq", w, v) * x[:, 2 * n:])


class SplitDepthwise(nn.Module):
    """Depthwise conv as exact sums of kernels <= 15 (wider ones leave the Neural Engine).

    y[t] = sum_j w[j] x[t + j - left].
    """

    def __init__(self, weight, bias, left, groups=None):
        super().__init__()
        c, _, k = weight.shape
        groups = groups or c
        self.parts, self.starts = nn.ModuleList(), []
        for a in range(0, k, 15):
            n, off = min(15, k - a), a - left
            pad = max(-off, off + n - 1, 0)
            conv = nn.Conv2d(groups, c, (1, n), groups=groups, padding=(0, pad), bias=a == 0 and bias is not None)
            conv.weight.data = weight.data[:, :, a:a + n].reshape(c, 1, 1, n).clone()
            if conv.bias is not None:
                conv.bias.data = bias.data.clone()
            self.parts.append(conv)
            self.starts.append(off + pad)

    def forward(self, x):
        s = x.shape[-1]
        ys = [conv(x)[..., a:a + s] for conv, a in zip(self.parts, self.starts)]
        return sum(ys[1:], ys[0])


class ConvModule(nn.Module):
    def __init__(self, m, s):
        super().__init__()
        d = m.depthwise_conv
        self.a, self.b, k = conv1x1(m.in_proj), conv1x1(m.out_proj), d.kernel_size
        self.causal = SplitDepthwise(d.causal_conv.weight, d.causal_conv.bias, k // 2)
        self.chunk = SplitDepthwise(d.chunkwise_conv.weight, d.chunkwise_conv.bias, k // 2)
        # Chunk-edge corrections, placed by correlating one-hot "first frame" and "last frame" signals with the
        # time-reversed kernels. The right one belongs at the last real frame, not at the end of the window.
        self.left = SplitDepthwise(d.chunkwise_conv_scale.data[0].flip(-1)[:, None], None, k - 1, groups=1)
        self.right = SplitDepthwise(d.chunkwise_conv_scale.data[1].flip(-1)[:, None], None, 0, groups=1)

    def forward(self, x, keep, first, last):
        x = self.a(x)
        n = x.shape[1] // 2
        x = x[:, :n] * torch.sigmoid(x[:, n:]) * keep
        return self.b(swoosh_r(self.causal(x) + self.chunk(x) * (1.0 + self.left(first) + self.right(last))))


class Layer(nn.Module):
    def __init__(self, m, pos_emb, s, pos_mode):
        super().__init__()
        self.attn = Attention(m.self_attn_weights, pos_emb, s, pos_mode)
        self.sa1, self.sa2 = SelfAttention(m.self_attn1), SelfAttention(m.self_attn2)
        self.ff1, self.ff2, self.ff3 = (FeedForward(f) for f in (m.feed_forward1, m.feed_forward2, m.feed_forward3))
        self.nonlin = NonlinAttention(m.nonlin_attention)
        self.conv1, self.conv2 = ConvModule(m.conv_module1, s), ConvModule(m.conv_module2, s)
        self.norm, self.bypass, self.mid = BiasNorm(m.norm), Bypass(m.bypass.bypass_scale), Bypass(m.bypass_mid.bypass_scale)

    def forward(self, x, keep, first, last, key_bias):
        orig, w = x, self.attn(x, key_bias)
        x = x + self.ff1(x)
        x = x + self.nonlin(x, w[:1])
        x = x + self.sa1(x, w)
        x = x + self.conv1(x, keep, first, last)
        x = x + self.ff2(x)
        x = self.mid(orig, x)
        x = x + self.sa2(x, w)
        x = x + self.conv2(x, keep, first, last)
        x = x + self.ff3(x)
        return self.bypass(orig, self.norm(x))


class Downsample(nn.Module):
    def __init__(self, m, c):
        super().__init__()
        n = m.bias.numel()
        self.conv = nn.Conv2d(c, c, (1, n), stride=(1, n), groups=c, bias=False)
        self.conv.weight.data = m.bias.data.softmax(0).reshape(1, 1, 1, n).repeat(c, 1, 1, 1)

    def forward(self, x):
        return self.conv(x)


class Stack(nn.Module):
    def __init__(self, m, ds, c, s, pos_mode):
        super().__init__()
        enc, self.ds = (m.encoder if ds > 1 else m), ds
        pos = enc.encoder_pos(torch.zeros(s // ds, 1, c))
        self.layers = nn.ModuleList(Layer(l, pos, s // ds, pos_mode) for l in enc.layers)
        if ds > 1:
            self.down, self.combine = Downsample(m.downsample, c), Bypass(m.out_combiner.bypass_scale)

    def forward(self, x, keep):
        orig, ds = x, self.ds
        if ds > 1:
            x, keep = self.down(x), keep[..., ::ds]
        bias = (keep - 1.0) * 1000.0
        last = keep - torch.cat([keep[..., 1:], torch.zeros(1, 1, 1, 1)], -1)
        first = torch.relu(keep - torch.cat([torch.zeros(1, 1, 1, 1), keep[..., :-1]], -1))
        for l in self.layers:
            x = l(x, keep, first, last, bias)
        if ds > 1:
            x = self.combine(orig, F.interpolate(x, scale_factor=(1.0, float(ds)), mode="nearest"))
        return x


class AneEncoder(nn.Module):
    """features (1, 1, T, 80), mask (1, 1, 1, S) with 1 = real frame (a multiple of 8 of them), language int32 (1,) -> (1, 512, 1, S / 2)."""

    def __init__(self, ref, frames, pos_mode="const", languages=5):
        super().__init__()
        s = (frames - 7) // 2
        assert s % 8 == 0, s
        e, z = ref.encoder_embed, ref.encoder
        self.s, self.dims = s, z.encoder_dim
        self.c0, self.c1, self.c2 = e.conv[0], e.conv[4], e.conv[7]
        self.dw, self.p1, self.p2 = e.convnext.depthwise_conv, e.convnext.pointwise_conv1, e.convnext.pointwise_conv2
        self.out = nn.Conv2d(128, self.dims[0], (1, 19))
        self.out.weight.data = e.out.weight.data.reshape(self.dims[0], 128, 1, 19).clone()
        self.out.bias.data = e.out.bias.data.clone()
        self.norm = BiasNorm(e.out_norm)
        self.register_buffer("lang", ref.lang_embed.weight.data[:languages].clone())
        self.stacks = nn.ModuleList(
            Stack(m, ds, c, s, pos_mode) for m, ds, c in zip(z.encoders, z.downsampling_factor, self.dims))
        self.down = Downsample(z.downsample_output, max(self.dims))

    def forward(self, features, mask, language):
        x = swoosh_r(self.c2(swoosh_r(self.c1(swoosh_r(self.c0(features))))))
        x = x * mask.permute(0, 1, 3, 2)  # upstream's ConvNeXt sees zeros past the end
        x = x + self.p2(swoosh_l(self.p1(self.dw(x))))
        x = self.norm(self.out(x).permute(0, 1, 3, 2))
        x = x + self.lang[language.long()].reshape(1, -1, 1, 1)
        outs = []
        for stack, c in zip(self.stacks, self.dims):
            have = x.shape[1]
            x = x[:, :c] if c <= have else torch.cat([x, torch.zeros(1, c - have, 1, self.s)], 1)
            x = stack(x, mask)
            outs.append(x)
        pieces, cur = [outs[-1]], self.dims[-1]
        for i in range(len(outs) - 2, -1, -1):
            if self.dims[i] > cur:
                pieces.append(outs[i][:, cur:self.dims[i]])
                cur = self.dims[i]
        return self.down(torch.cat(pieces, 1))
