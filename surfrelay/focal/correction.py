"""CUDA inference for the 48-channel, post-decoder phase correction."""

import torch
import triton
import triton.language as tl


@triton.jit
def _luma(rgb, gray, count: tl.constexpr, balanced: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    a = tl.load(rgb + 3 * i, i < count, 0).to(tl.float32)
    b = tl.load(rgb + 3 * i + 1, i < count, 0).to(tl.float32)
    c = tl.load(rgb + 3 * i + 2, i < count, 0).to(tl.float32)
    if balanced:
        value = (3 * a + 2 * b + 3 * c) * 0.125
    else:
        value = (a + 2 * b + c) * 0.25
    tl.store(gray + i, value, i < count)


@triton.jit
def _filter(gray, result, h: tl.constexpr, w: tl.constexpr, horizontal: tl.constexpr):
    i = tl.program_id(0) * 512 + tl.arange(0, 512)
    valid = i < 2 * h * w
    x, y = i % w, i // w % h
    total = tl.full((512,), 0.0, tl.float32)
    for dx in tl.static_range(-horizontal, horizontal + 1):
        col = i - x + tl.maximum(0, tl.minimum(w - 1, x + dx))
        up = tl.load(gray + tl.where(y == 0, col, col - w), valid, 0).to(tl.float32)
        mid = tl.load(gray + col, valid, 0).to(tl.float32)
        down = tl.load(gray + tl.where(y == h - 1, col, col + w), valid, 0).to(tl.float32)
        total += (up + 2 * mid + down) * (2 - tl.abs(dx))
    tl.store(result + i, total / (8 + 8 * horizontal), valid)


@triton.jit
def _slope(row, col, valid, w: tl.constexpr, stride: tl.constexpr):
    center = tl.minimum(w - 1, tl.maximum(0, col))
    lo = tl.load(row + stride * tl.maximum(0, center - 1), valid, 0).to(tl.float32)
    hi = tl.load(row + stride * tl.minimum(w - 1, center + 1), valid, 0).to(tl.float32)
    return (hi - lo) * 0.5


@triton.jit
def _features(
    rgb,
    base,
    out,
    h: tl.constexpr,
    w: tl.constexpr,
    block: tl.constexpr,
    ncc: tl.constexpr,
    symmetric: tl.constexpr,
    gradient: tl.constexpr,
    project_y: tl.constexpr,
    cubic: tl.constexpr,
    stride: tl.constexpr,
):
    rgb = rgb + stride // 2
    cell = tl.program_id(0) * block + tl.arange(0, block)
    phase = tl.arange(0, 16)
    cols: tl.constexpr = (w + 3) // 4
    live = cell < ((h + 3) // 4) * cols
    y = (cell // cols)[:, None] * 4 + phase[None, :] // 4
    x = (cell % cols)[:, None] * 4 + phase[None, :] % 4
    valid = (x < w) & (y < h)
    d = tl.load(base + y * w + x, valid, 0.0).to(tl.float32)
    left = tl.load(rgb + (y * w + x) * stride, valid, 0).to(tl.float32)
    dest = out + cell * 48
    mean = tl.sum(d, 1) / 16
    centered = d - mean[:, None]
    gray = left / 32
    gray -= (tl.sum(gray, 1) / 16)[:, None]
    tl.store(dest + 27, mean / 48, live)
    tl.store(dest + 28, 10 / tl.maximum(3.0, mean), live)
    tl.store(dest + 29, mean - tl.floor(mean), live)
    tl.store(dest + 30, tl.sqrt(tl.sum(gray * gray, 1) / 16), live)
    tl.store(dest + 31, tl.minimum(4.0, tl.sqrt(tl.sum(centered * centered, 1) / 16)), live)
    tl.store(
        dest[:, None] + 32 + phase[None, :],
        tl.maximum(-3.0, tl.minimum(3.0, centered)),
        live[:, None],
    )
    coord = x - d
    start = tl.floor(coord)
    offset = start.to(tl.int32)
    frac = coord - start
    right = rgb + stride * ((h + y) * w)
    if project_y:
        up = tl.load(rgb + stride * (tl.maximum(0, y - 1) * w + x), valid, 0).to(tl.float32)
        down = tl.load(rgb + stride * (tl.minimum(h - 1, y + 1) * w + x), valid, 0).to(tl.float32)
        slope = (down - up) / 32
        slope -= (tl.sum(slope, 1) / 16)[:, None]
        energy = tl.sum(slope * slope, 1) + 0.25
    if gradient:
        lhs = _slope(rgb + stride * y * w, x, valid, w, stride)
    for i in tl.static_range(9):
        shift = (i - 4) * 0.25
        if i == 0:
            shift = -2.0
        if i == 1:
            shift = -1.0
        if i == 7:
            shift = 1.0
        if i == 8:
            shift = 2.0
        if symmetric:
            u = coord + shift
            anchor = tl.floor(u + 0.5)
            ix = anchor.to(tl.int32)
            direction = tl.where(u >= anchor, 1, -1)
            alpha = tl.abs(u - anchor) * 0.5
            neighbor = tl.minimum(w - 1, tl.maximum(0, x - direction))
            other = tl.load(rgb + (y * w + neighbor) * stride, valid, 0).to(tl.float32)
            reference = left + alpha * (other - left)
        else:
            u = frac + shift
            ix = offset + tl.floor(u).to(tl.int32)
            direction = 1
            alpha = u - tl.floor(u)
            reference = left
        a = tl.load(right + stride * tl.minimum(w - 1, tl.maximum(0, ix)), valid, 0).to(tl.float32)
        b = tl.load(right + stride * tl.minimum(w - 1, tl.maximum(0, ix + direction)), valid, 0).to(
            tl.float32
        )
        sample = a + alpha * (b - a)
        if gradient:
            g0 = _slope(right, ix, valid, w, stride)
            g1 = _slope(right, ix + 1, valid, w, stride)
            if cubic:
                step = b - a
                correction = alpha * (1 - alpha) * ((1 - alpha) * (g0 - step) - alpha * (g1 - step))
                sample += tl.where((ix >= 0) & (ix < w - 1), correction, 0.0)
        error = sample - reference
        error = tl.maximum(-4.0, tl.minimum(4.0, error / 16))
        bias = tl.sum(error, 1) / 16
        if project_y:
            residual = error - bias[:, None]
            scale = tl.sum(residual * slope, 1) / energy
            cost = tl.abs(residual - tl.maximum(-0.75, tl.minimum(0.75, scale))[:, None] * slope)
        else:
            cost = tl.abs(error)
        tl.store(dest + i * 3, tl.sum(cost, 1) / 16, live)
        if gradient:
            contrast = tl.minimum(4.0, tl.abs(g0 + alpha * (g1 - g0) - lhs) / 8)
        else:
            contrast = tl.abs(error - bias[:, None])
        tl.store(dest + i * 3 + 1, tl.sum(contrast, 1) / 16, live)
        if ncc:
            ref = reference - (tl.sum(reference, 1) / 16)[:, None]
            target = sample - (tl.sum(sample, 1) / 16)[:, None]
            norm = tl.sqrt((tl.sum(ref * ref, 1) + 64) * (tl.sum(target * target, 1) + 64))
            tl.store(dest + i * 3 + 2, 1 - tl.sum(ref * target, 1) / norm, live)
        else:
            tl.store(dest + i * 3 + 2, bias, live)


@triton.jit
def _apply(base, delta, output, h: tl.constexpr, w: tl.constexpr, radius: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = idx < h * w
    x, y = idx % w, idx // w
    cell = (y // 4) * ((w + 3) // 4) + x // 4
    phase = (y % 4) * 4 + x % 4
    shift = tl.load(delta + cell * 16 + phase, valid, 0).to(tl.float32)
    d = tl.load(base + idx, valid, 0)
    tl.store(output + idx, tl.maximum(0.25, d + radius * (2 * tl.sigmoid(2 * shift) - 1)), valid)


def features(rgb, base, ncc=False, symmetric=False, gradient=False, project_y=False, sampling=None):
    cubic = sampling in ("cubic", "lumacubic")
    if cubic and not gradient:
        raise ValueError("cubic requires horizontal gradients")
    if gradient and symmetric:
        raise ValueError("gradient uses fixed left coordinates")
    h, w = base.shape
    if not (rgb.shape == (2, h, w, 3) and rgb.is_contiguous() and base.is_contiguous()):
        raise ValueError("phase input layout")
    rows, cols = (h + 3) // 4, (w + 3) // 4
    if sampling in ("luma", "lumacubic", "balanced", "vertical", "smooth"):
        gray = torch.empty((2, h, w, 1), device=rgb.device, dtype=torch.float16)
        _luma[(triton.cdiv(2 * h * w, 512),)](rgb, gray, 2 * h * w, sampling == "balanced")
        rgb = gray
        if sampling in ("vertical", "smooth"):
            rgb = torch.empty_like(gray)
            _filter[(triton.cdiv(2 * h * w, 512),)](gray, rgb, h, w, int(sampling == "smooth"))
    result = torch.empty((1, rows, cols, 48), device=base.device, dtype=torch.float16)
    _features[(triton.cdiv(rows * cols, 16),)](
        rgb, base, result, h, w, 16, ncc, symmetric, gradient, project_y, cubic, rgb.shape[-1]
    )
    return result.permute(0, 3, 1, 2)


def refine(
    model,
    rgb,
    base,
    ncc=False,
    symmetric=False,
    gradient=False,
    project_y=False,
    sampling=None,
    propagate=True,
    belief=None,
):
    delta = model(features(rgb, base, ncc, symmetric, gradient, project_y, sampling)).contiguous(
        memory_format=torch.channels_last
    )
    result = torch.empty_like(base)
    _apply[(triton.cdiv(base.numel(), 256),)](base, delta, result, *base.shape, model.radius)
    if propagate and hasattr(model, "selector"):
        from . import sparse

        args = (model.selector, rgb, result, model.threshold, model.gate)
        if belief is None:
            return sparse.propagate(*args)
        return sparse.propagate(*args, belief)
    return result
