"""Shared camera focus compensation for a rectified uint8 stereo pair."""

import torch
import triton
import triton.language as tl


@triton.jit
def _energy(image, sums, width, count, B: tl.constexpr):
    tid = tl.program_id(0)
    i = tid * B + tl.arange(0, B)
    row = i // (width - 2)
    offset = 3 * (4 * row * width + i % (width - 2)) + 1
    a = tl.load(image + offset, i < count, 0).to(tl.float32)
    b = tl.load(image + offset + 3, i < count, 0).to(tl.float32)
    c = tl.load(image + offset + 6, i < count, 0).to(tl.float32)
    g = b - a
    h = c - b - g
    tl.store(sums + 2 * tid, tl.sum(g * g, 0))
    tl.store(sums + 2 * tid + 1, tl.sum(h * h, 0))


@triton.jit
def _gain(sums, value, count, B: tl.constexpr):
    i = tl.arange(0, B)
    g = tl.sum(tl.load(sums + 2 * i, i < count, 0), 0)
    h = tl.sum(tl.load(sums + 2 * i + 1, i < count, 0), 0)
    # Use Q8 gain to keep quantization independent of the filtering backend.
    scale = tl.maximum(0.0, tl.minimum(3.0, (1.0 - h / tl.maximum(g, 1.0)) * 5.0))
    tl.store(value, tl.where(g > 0, (scale * 256 + 0.5).to(tl.int32), 0))


@triton.jit
def _apply(image, output, gain, height, width, size, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < size
    center = tl.load(image + i, mask, 0).to(tl.int32)
    strength = tl.load(gain)
    if strength > 0:
        x = i // 3 % width
        y = i // (3 * width) % height
        blur = tl.full((B,), 0, tl.int32)
        for v in tl.static_range(-1, 2):
            row = tl.minimum(height - 1, tl.maximum(y + v, 0)) - y
            for u in tl.static_range(-1, 2):
                col = tl.minimum(width - 1, tl.maximum(x + u, 0)) - x
                px = tl.load(image + i + 3 * (row * width + col), mask, 0).to(tl.int32)
                blur += px * (2 - u * u) * (2 - v * v)
        center += ((16 * center - blur) * strength + 2048) >> 12
    tl.store(output + i, tl.maximum(0, tl.minimum(center, 255)), mask)


def strength(left):
    h, w, c = left.shape
    if not left.is_contiguous() or left.dtype != torch.uint8 or c != 3 or w < 3 or h < 1:
        raise ValueError("expected contiguous RGB bytes")
    n = triton.cdiv(h, 4) * (w - 2)
    blocks = triton.cdiv(n, 512)
    sums = torch.empty((blocks, 2), device=left.device, dtype=torch.float32)
    gain = torch.empty((), device=left.device, dtype=torch.int32)
    _energy[(blocks,)](left, sums, w, n, 512)
    _gain[(1,)](sums, gain, blocks, triton.next_power_of_2(blocks))
    return gain


def filter_view(image, gain, result=None):
    h, w, c = image.shape
    if not image.is_contiguous() or image.dtype != torch.uint8 or c != 3:
        raise ValueError("expected contiguous RGB bytes")
    if result is None:
        result = torch.empty_like(image)
    elif (
        result.shape != image.shape
        or result.device != image.device
        or result.dtype != image.dtype
        or not result.is_contiguous()
        or result.data_ptr() == image.data_ptr()
    ):
        raise ValueError("focus filter requires separate buffers")
    if gain.device != image.device or gain.dtype != torch.int32 or gain.numel() != 1:
        raise ValueError("expected a single Q8 gain")
    _apply[(triton.cdiv(image.numel(), 512),)](image, result, gain, h, w, image.numel(), 512)
    return result
