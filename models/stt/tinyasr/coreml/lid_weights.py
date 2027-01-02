"""Reads Telegram's tinylid.bin (4-bit weights, one fp16 scale per 32) as the state dict lid_convert.py takes."""
import struct
import numpy as np, torch

def read(path):
    """(language codes as stored, {name: tensor}, mel filters [80, 201], {name: (codes, scales, group)})"""
    buf, at = open(path, "rb").read(), 0
    def take(n):
        nonlocal at
        assert at + n <= len(buf), "truncated"; at += n; return buf[at - n:at]
    u32 = lambda: struct.unpack("<I", take(4))[0]
    assert take(4) == b"TLID" and u32() == 1
    mels, d, heads, layers, n = (u32() for _ in range(5)); ffn = [u32() for _ in range(layers)]
    assert (mels, d, heads, layers) == (80, 384, 6, 4)
    codes = [take(take(1)[0]).decode() for _ in range(n)]
    filters = np.frombuffer(take(mels * 201 * 4), "<f4").reshape(mels, 201)
    s, q4 = {}, {}
    def mat(name, rows, cols, shape):
        kind = take(1)[0]; assert (u32(), u32()) == (rows, cols), name
        if kind == 0: v = np.frombuffer(take(rows * cols * 4), "<f4")
        else:
            group = u32(); sc = np.frombuffer(take(rows * cols // group * 2), "<f2").astype(np.float32)
            b = np.frombuffer(take(rows * cols // 2), np.uint8); c = np.stack([b & 15, b >> 4], 1).reshape(-1).astype(np.int8) - 8
            v = c * np.repeat(sc, group); q4[name] = (c.reshape(shape), sc, group)
        s[name] = torch.tensor(np.array(v, np.float32).reshape(shape))
    vec = lambda name, k: mat(name, k, 1, (k,))
    def lin(p, rows, cols, bias=True, shape=None):
        mat(p + ".weight", rows, cols, shape or (rows, cols))
        if bias: vec(p + ".bias", rows)
    def norm(p): vec(p + ".weight", d); vec(p + ".bias", d)
    lin("encoder.conv1", d, mels * 3, shape=(d, mels, 3)); lin("encoder.conv2", d, d * 3, shape=(d, d, 3))
    for i, f in enumerate(ffn):
        p = f"encoder.layers.{i}."
        norm(p + "self_attn_layer_norm"); lin(p + "self_attn.q_proj", d, d); lin(p + "self_attn.k_proj", d, d, False)
        lin(p + "self_attn.v_proj", d, d); lin(p + "self_attn.out_proj", d, d)
        norm(p + "final_layer_norm"); lin(p + "fc1", f, d); lin(p + "fc2", d, f)
    norm("encoder.layer_norm"); mat("attn.weight", 1, d, (1, d)); vec("attn.bias", 1); norm("norm"); lin("head", n, d)
    assert at == len(buf), (at, len(buf))
    return codes, s, filters, q4
