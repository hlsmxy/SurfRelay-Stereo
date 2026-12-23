"""Batch-one FP32 posterior moments for the 48-bin SurfRelay readout."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _moment(
    logits,
    readout,
    prob,
    coarse,
    cells,
    LD: tl.constexpr,
    LX: tl.constexpr,
    RD: tl.constexpr,
    RX: tl.constexpr,
    ADJUST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 64)
    valid = (pos[:, None] < cells) & (d[None, :] < 48)
    idx = pos[:, None] * LX + d[None, :] * LD
    score = tl.load(logits + idx, valid, other=-float("inf")).to(tl.float32)
    if ADJUST:
        ridx = pos[:, None] * RX + (163 + d[None, :]) * RD
        residual = tl.load(readout + ridx, valid, other=0).to(tl.float32)
        score = score + 5.0 * libdevice.tanh(0.2 * residual)
    weights = tl.exp(score - tl.max(score, 1)[:, None])
    mass = weights / tl.sum(weights, 1)[:, None]
    if not ADJUST:
        tl.store(prob + pos[:, None] + cells * d[None, :], mass, valid)
    value = 4.0 * tl.sum(mass * d[None, :], 1)
    tl.store(coarse + pos, value, pos < cells)


def moment(logits, readout=None):
    h, w = logits.shape[-2:]
    for tensor, channels in ((logits, 48), (readout, 211)):
        if tensor is None:
            continue
        if (
            tensor.shape != (1, channels, h, w)
            or tensor.stride(2) != w * tensor.stride(3)
            or not tensor.is_cuda
            or tensor.device != logits.device
        ):
            raise ValueError("wrong posterior layout")
    cells = h * w
    coarse = torch.empty((1, 1, h, w), dtype=torch.float32, device=logits.device)
    adjusted = readout is not None
    prob = (
        None if adjusted else torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    )
    _moment[(triton.cdiv(cells, 32),)](
        logits,
        readout,
        prob,
        coarse,
        cells,
        logits.stride(1),
        logits.stride(3),
        readout.stride(1) if adjusted else 0,
        readout.stride(3) if adjusted else 0,
        adjusted,
        32,
        num_warps=4,
    )
    return prob, coarse
