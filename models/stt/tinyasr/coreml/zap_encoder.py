"""Fixed-window TinyASR Zapformer encoder in (1, C, 1, S) layout for Core ML, written from rust/src/zapformer.rs."""
import math
import torch
import torch.nn.functional as F
from torch import nn
from ane_encoder import SplitDepthwise

NUM_FREQS = 64


def swash(x):
    y = 4.0 * x - 1.0
    return 0.25 * (torch.relu(y) + torch.log1p(torch.exp(-torch.abs(y)))) - 0.08 * x - 0.07831542


def sigmoid(x):
    """The Neural Engine's own sigmoid is a table 10 times coarser than this; the error grows through the layers."""
    return 1.0 / (1.0 + torch.exp(-x.clamp(min=-10.0)))


def silu(x):
    a = x.abs()
    e = torch.exp(-a)
    return torch.relu(x) - a * e / (1.0 + e)


def conv(w, b=None, kernel=(1, 1), **k):
    c = nn.Conv2d(w.shape[1] * k.get("groups", 1), w.shape[0], kernel, bias=b is not None, **k)
    c.weight.data = w.reshape(c.weight.shape).clone().float()
    if b is not None:
        c.bias.data = b.clone().float()
    return c


def lin(sd, k):
    return conv(sd[k + ".weight"], sd.get(k + ".bias"))


def angular_freq_basis(t):
    low, n = 0.001, NUM_FREQS
    lo, hi = math.log(low), math.log(1 + low)
    f = torch.zeros(n, dtype=torch.float64)
    f[1:] = math.pi * (torch.exp(lo + (hi - lo) * torch.arange(1, n, dtype=torch.float64) / (n - 1)) - low)
    d = f[1:] - f[:-1]
    wl, wr = torch.cat([d[:1], d]), torch.cat([d, d[-1:]])
    sf = 0.5 * (wl + wr)
    lag = torch.arange(1, t, dtype=torch.float64)[:, None]
    a, r, l, t2 = f * lag, (f - wr) * lag, (f + wl) * lag, lag * lag
    re = ((a.cos() - r.cos()) / (wr * t2) + (a.cos() - l.cos()) / (wl * t2)) / sf
    im = ((a.sin() - r.sin()) / (wr * t2) + (a.sin() - l.sin()) / (wl * t2)) / sf
    zero = torch.cat([torch.ones(1, n), torch.zeros(1, n)], 1).double()
    return torch.cat([torch.cat([re, -im], 1).flip(0), zero, torch.cat([re, im], 1)]).float()


class RmsNorm(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.scale, self.eps2 = float(sd[k + ".scale"]), max(float(sd[k + ".eps"]) ** 2, 1e-12)

    def forward(self, x):
        return x * (self.scale * torch.rsqrt((x * x).mean(1, keepdim=True) + self.eps2))


class CausalSeqNorm(nn.Module):
    def __init__(self, sd, k, s):
        super().__init__()
        self.scale, self.offset = float(sd[k + ".scale"]), float(sd[k + ".offset"])
        frames = 100.0 * abs(float(sd[k + ".ballast_frames"]))
        n = torch.arange(1, s + 1).float()
        self.register_buffer("a", (n / (frames + n)).reshape(1, 1, 1, s))
        self.register_buffer("b", (frames * float(sd[k + ".ballast_rms"]) ** 2 / (frames + n)).reshape(1, 1, 1, s))

    def forward(self, x, mean):
        power = torch.matmul((x * x).mean(1, keepdim=True), mean) * self.a + self.b
        return x * (self.scale * torch.rsqrt(power) + self.offset)


class Ffn(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")

    def forward(self, x):
        return self.b(silu(self.a(x)))


class Conv(nn.Module):
    def __init__(self, sd, k):
        super().__init__()
        self.a, self.b = lin(sd, k + ".in_proj"), lin(sd, k + ".out_proj")
        w = sd[k + ".depthwise_conv.weight"]
        self.dw = SplitDepthwise(w.reshape(w.shape[0], 1, -1).float(), None, w.shape[-1] - 1)
        self.register_buffer("wm", sd[k + ".weighted_mean.weights"].reshape(1, -1, 1, 1).clone().float())

    def forward(self, x, keep, mean):
        x = self.a(3.0 * x)
        n = x.shape[1] // 2
        v = x[:, :n] * keep
        return self.b(silu((self.dw(v) + torch.matmul(v, mean) * self.wm) * sigmoid(x[:, n:])))


class Attention(nn.Module):
    def __init__(self, sd, k, h, qd, pd, basis):
        super().__init__()
        self.h, self.qd, self.pd = h, qd, pd
        self.norm = RmsNorm(sd, k + ".in_norm")
        self.qkp, self.vg, self.out = (lin(sd, f"{k}.{n}") for n in ("qkp_in_proj", "vg_in_proj", "out_proj"))
        self.register_buffer("wm", sd[k + ".weighted_mean.weights"].reshape(1, -1, 1, 1).clone().float())
        self.register_buffer("pos", (sd[k + ".rel_pos.weight"].reshape(h * pd, -1).float() @ basis.T).reshape(h, pd, -1))

    def forward(self, x_qkp, x_vg, keep, mean, bias):
        h, qd, s = self.h, self.qd, x_vg.shape[-1]
        y = self.qkp(self.norm(x_qkp))
        q, k = y[:, :h * qd].reshape(h, qd, 1, s) * qd ** -0.5, y[:, h * qd:2 * h * qd].reshape(h, qd, 1, s)
        p = y[:, 2 * h * qd:].reshape(h, self.pd, s)
        r = F.pad(torch.matmul(p.transpose(1, 2), self.pos), (1, 0))
        pos = r.reshape(h, 2 * s, s)[:, 1:].reshape(h, s, 2 * s - 1)[:, :, :s]
        w = (torch.einsum("hcoq,hcok->hqok", q, k) + pos.reshape(h, s, 1, s) + bias).softmax(-1)
        y = self.vg(x_vg)
        c = y.shape[1] // 3
        v = y[:, :c] * sigmoid(y[:, c:2 * c]) * keep
        o = torch.einsum("hqok,hcok->hcoq", w, v.reshape(h, c // h, 1, s)).reshape(1, c, 1, s)
        return self.out((o + torch.matmul(v, mean) * self.wm) * sigmoid(y[:, 2 * c:]))


class Layer(nn.Module):
    def __init__(self, sd, k, h, qd, pd, basis, s):
        super().__init__()
        self.ff1, self.attn = Ffn(sd, k + ".feed_forward1"), Attention(sd, k + ".self_attn", h, qd, pd, basis)
        self.has_conv = k + ".conv_module.in_proj.weight" in sd
        if self.has_conv:
            self.conv, self.ff2 = Conv(sd, k + ".conv_module"), Ffn(sd, k + ".feed_forward2")
        self.norm = CausalSeqNorm(sd, k + ".norm", s)

    def forward(self, orig, keep, mean, bias):
        x = orig + self.ff1(orig)
        x = x + self.attn(orig, x, keep, mean, bias)
        if self.has_conv:
            x = x + self.conv(x, keep, mean)
            x = x + self.ff2(x)
        return self.norm(orig + 0.25 * (x - orig), mean).clamp(-5.0, 5.0)


class Stack(nn.Module):
    def __init__(self, sd, rc, i, d0, s):
        super().__init__()
        g, k = (lambda n: rc[f"{n}.{i}"]), f"encoder.encoders.{i}"
        self.ds, dim = g("downsampling_factor"), g("encoder_dim")
        s //= self.ds
        # `ds` frames of d0 channels are one input row: a strided convolution. Its transpose on the way back is a plain
        # convolution and a reshape: the Neural Engine computes the 4x transposed convolution wrong.
        p = sd[k + ".proj.weight"]
        w = sd[k + ".proj.weight"].float().reshape(dim, self.ds, d0).permute(0, 2, 1).reshape(dim, d0, 1, self.ds)
        self.down = nn.Conv2d(d0, dim, (1, self.ds), stride=(1, self.ds), bias=False)
        self.down.weight.data, self.up = w.contiguous().clone(), conv(p.T.contiguous())
        self.scale, self.res = float(sd[k + ".input_scale"]), [float(v) for v in sd[k + ".residual_scales"]]
        basis = angular_freq_basis(s)
        self.layers = nn.ModuleList(
            Layer(sd, f"{k}.layers.{l}", g("num_heads"), g("query_head_dim"), g("pos_head_dim"), basis, s)
            for l in range(g("num_encoder_layers")))
        # x @ mean: the mean of all frames up to each one
        self.register_buffer("mean", torch.triu(torch.ones(s, s)) / torch.arange(1, s + 1).float())

    def forward(self, full, keep):
        keep, x = keep[..., ::self.ds], self.down(full)
        bypass, x, bias = x * self.res[0], x * self.scale, (keep - 1.0) * 1000.0
        for l, r in zip(self.layers, self.res[1:]):
            x = l(x, keep, self.mean, bias)
            bypass = bypass + x * r
        y = self.up(bypass)
        y = y.reshape(1, self.ds, -1, y.shape[-1]).permute(0, 2, 3, 1)
        return full + y.reshape(1, full.shape[1], 1, -1)


class ZapEncoder(nn.Module):
    """Same contract as AneEncoder: features (1, 1, T, 80), mask (1, 1, 1, S), language (1,) -> (1, 512, 1, S / 2)."""

    def __init__(self, sd, rc, frames):
        super().__init__()
        e, d0 = "encoder_embed.", rc["encoder_dim.0"]
        self.s = s = (frames - 7) // 2
        assert s % 8 == 0 and rc["output_downsampling_factor"] == 2, s
        c = lambda n, st, pad: conv(sd[f"{e}conv.{n}.weight"], sd[f"{e}conv.{n}.bias"], (3, 3), stride=st, padding=pad)
        self.c0, self.c1, self.c2 = c(0, (1, 1), (0, 1)), c(3, (2, 2), 0), c(5, (1, 2), 0)
        n = e + "convnext."
        self.dw = conv(sd[n + "depthwise_conv.weight"], sd[n + "depthwise_conv.bias"], (7, 7), padding=3, groups=128)
        self.p1, self.p2 = lin(sd, n + "pointwise_conv1"), lin(sd, n + "pointwise_conv2")
        self.out = conv(sd[e + "out.weight"].reshape(d0, 128, 19), sd[e + "out.bias"], (1, 19))
        self.register_buffer("lang", sd["lang_embed.weight"][:rc["n_langs"]].clone().float())
        self.stacks = nn.ModuleList(Stack(sd, rc, i, d0, s) for i in range(rc["n_stacks"]))
        self.norm = RmsNorm(sd, "encoder.out_norm")

    def forward(self, features, mask, language):
        x = swash(self.c2(swash(self.c1(swash(self.c0(features))))))
        x = x * mask.permute(0, 1, 3, 2)
        x = x + self.p2(swash(self.p1(self.dw(x))))
        x = 0.15 * self.out(x).permute(0, 1, 3, 2) + self.lang[language.long()].reshape(1, -1, 1, 1)
        for stack in self.stacks:
            x = stack(x, mask)
        return self.norm(torch.cat([x[..., 0::2], x[..., 1::2]], 1))
