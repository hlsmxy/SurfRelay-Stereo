"""Triton evaluation of the three separable depthwise attention paths."""

from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _horizontal(
    x,
    a,
    b,
    c,
    wa,
    wb,
    wc,
    ba,
    bb,
    bc,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < H * W * C
    ch = i % C
    col = (i // C) % W
    sa = tl.full((B,), 0.0, tl.float32)
    sb = tl.full((B,), 0.0, tl.float32)
    sc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(-10, 11):
        pixel = tl.load(x + i + j * C, valid & (col + j >= 0) & (col + j < W), 0.0).to(tl.float32)
        if j >= -3 and j <= 3:
            sa += pixel * tl.load(wa + ch * 7 + j + 3).to(tl.float32)
        if j >= -5 and j <= 5:
            sb += pixel * tl.load(wb + ch * 11 + j + 5).to(tl.float32)
        sc += pixel * tl.load(wc + ch * 21 + j + 10).to(tl.float32)
    tl.store(a + i, sa + tl.load(ba + ch), valid)
    tl.store(b + i, sb + tl.load(bb + ch), valid)
    tl.store(c + i, sc + tl.load(bc + ch), valid)


@triton.jit
def _column(
    x,
    w,
    b,
    i,
    ch,
    valid,
    total: tl.constexpr,
    stride: tl.constexpr,
    r: tl.constexpr,
    B: tl.constexpr,
):
    acc = tl.full((B,), 0.0, tl.float32)
    for j in tl.static_range(-r, r + 1):
        pos = i + j * stride
        pixel = tl.load(x + pos, valid & (pos >= 0) & (pos < total), 0.0).to(tl.float32)
        acc += pixel * tl.load(w + ch * (2 * r + 1) + j + r).to(tl.float32)
    return (acc + tl.load(b + ch)).to(tl.float16)


@triton.jit
def _vertical(
    x,
    a,
    b,
    c,
    wa,
    wb,
    wc,
    ba,
    bb,
    bc,
    y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < H * W * C
    ch = i % C
    out = tl.load(x + i, valid, 0.0)
    out += _column(a, wa, ba, i, ch, valid, H * W * C, W * C, 3, B)
    out += _column(b, wb, bb, i, ch, valid, H * W * C, W * C, 5, B)
    out += _column(c, wc, bc, i, ch, valid, H * W * C, W * C, 10, B)
    tl.store(y + i, out, valid)


def attention(module, x):
    n, c, h, w = x.shape
    if n != 1 or x.dtype != torch.float16 or not x.is_contiguous(memory_format=torch.channels_last):
        raise ValueError("expected single NHWC FP16 feature map")
    a, b, d, y = (torch.empty_like(x) for _ in range(4))
    grid = (triton.cdiv(x.numel(), 256),)
    _horizontal[grid](
        x,
        a,
        b,
        d,
        module.conv0_1.weight,
        module.conv1_1.weight,
        module.conv2_1.weight,
        module.conv0_1.bias,
        module.conv1_1.bias,
        module.conv2_1.bias,
        h,
        w,
        c,
        256,
    )
    _vertical[grid](
        x,
        a,
        b,
        d,
        module.conv0_2.weight,
        module.conv1_2.weight,
        module.conv2_2.weight,
        module.conv0_2.bias,
        module.conv1_2.bias,
        module.conv2_2.bias,
        y,
        h,
        w,
        c,
        256,
    )
    return y


def forward(self, cost, features):
    return self.conv3(attention(self, self.conv0(features))) * cost


def install(agg):
    for module in (agg.att0, agg.att2, agg.att4):
        channels = module.conv0.out_channels
        for j, k in enumerate((7, 11, 21)):
            for axis, size in ((1, (1, k)), (2, (k, 1))):
                op = getattr(module, f"conv{j}_{axis}")
                if not (
                    op.groups == op.in_channels == op.out_channels == channels
                    and op.kernel_size == size
                    and op.bias is not None
                    and op.weight.is_contiguous()
                    and op.weight.dtype == torch.float16
                    and op.padding == tuple(v // 2 for v in size)
                    and op.stride == op.dilation == (1, 1)
                ):
                    raise ValueError("unexpected depthwise path")
        module.forward = MethodType(forward, module)
