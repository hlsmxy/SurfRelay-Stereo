"""FP16 NHWC pointwise projections with fused FasterNet epilogues."""

import torch
import triton
import triton.language as tl

TILES = {}


@triton.jit
def _linear(
    x,
    w,
    extra,
    out,
    rows,
    k: tl.constexpr,
    n: tl.constexpr,
    expand: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    col = tl.program_id(1) * bn + tl.arange(0, bn)
    acc = tl.full((bm, bn), 0, tl.float32)
    for step in range(tl.cdiv(k, bk)):
        chan = step * bk + tl.arange(0, bk)
        a = tl.load(
            x + m[:, None] * k + chan[None, :], (m[:, None] < rows) & (chan[None, :] < k), 0.0
        )
        b = tl.load(
            w + col[None, :] * k + chan[:, None], (chan[:, None] < k) & (col[None, :] < n), 0.0
        )
        acc = tl.dot(a, b, acc)
    idx = m[:, None] * n + col[None, :]
    mask = (m[:, None] < rows) & (col[None, :] < n)
    if expand:
        bias = tl.load(extra + col, col < n, 0.0).to(tl.float32)
        v = (acc + bias[None, :]).to(tl.float16).to(tl.float32)
        result = 0.5 * v * (1.0 + tl.erf(v * 0.7071067811865476))
    else:
        shortcut = tl.load(extra + idx, mask, 0.0)
        result = acc.to(tl.float16) + shortcut
    tl.store(out + idx, result, mask)


def project(x, weight, extra, expand):
    n, k = weight.shape[:2]
    rows = x.numel() // k
    y = torch.empty(
        (x.shape[0], n, *x.shape[2:]),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last,
    )
    bm, bn, bk, warps = TILES.get((k, n), (64, 64, 32, 4))
    _linear[(triton.cdiv(rows, bm), triton.cdiv(n, bn))](
        x, weight, extra, y, rows, k, n, expand, bm, bn, bk, num_warps=warps
    )
    return y


@triton.jit
def _spatial(
    x,
    w,
    y,
    height: tl.constexpr,
    width: tl.constexpr,
    k: tl.constexpr,
    bm: tl.constexpr,
    bk: tl.constexpr,
):
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    col = tl.arange(0, bk)
    channel = col < k
    live = row < height * width
    acc = tl.full((bm, bk), 0, tl.float32)
    for i in tl.static_range(9):
        r = row // width + i // 3 - 1
        c = row % width + i % 3 - 1
        inside = (r >= 0) & (r < height) & (c >= 0) & (c < width)
        idx = (r * width + c)[:, None] * (4 * k) + col[None, :]
        a = tl.load(x + idx, inside[:, None] & channel[None, :], 0.0)
        b = tl.load(
            w + (col[None, :] * 9 + i) * k + col[:, None], channel[None, :] & channel[:, None], 0.0
        )
        acc = tl.dot(a, b, acc)
    dest = row[:, None] * (4 * k) + col[None, :]
    valid = live[:, None] & channel[None, :]
    tl.store(y + dest, acc, valid)
    for group in tl.static_range(1, 4):
        off = dest + group * k
        tl.store(y + off, tl.load(x + off, valid, 0.0), valid)


def spatial(module, x):
    batch, channels, height, width = x.shape
    k = channels // 4
    weight = module.partial_conv3.weight
    if not (
        batch == 1
        and channels in (40, 48, 80, 96, 160, 192, 320)
        and x.dtype == weight.dtype == torch.float16
        and x.is_contiguous(memory_format=torch.channels_last)
        and weight.shape == (k, k, 3, 3)
        and weight.is_contiguous(memory_format=torch.channels_last)
    ):
        raise ValueError("expected batch-one NHWC partial convolution")
    y = torch.empty_like(x)
    bm, warps = TILES.get((k, 0), (32 if k >= 80 else 64, 4))
    _spatial[(triton.cdiv(height * width, bm),)](
        x, weight, y, height, width, k, bm, triton.next_power_of_2(k), num_warps=warps
    )
    return y


def forward(self, x):
    if x.dtype != torch.float16:
        raise ValueError("expected FP16 residual")
    x = x.contiguous(memory_format=torch.channels_last)
    mixed = self.spatial_mixing(x)
    a, _, _, b = self.mlp
    return project(project(mixed, a.weight, a.bias, True), b.weight, x, False)


def install(agg, use_spatial=False, *, encoder=False):
    from types import MethodType

    changed = 0
    for module in agg.modules():
        if type(module).__name__ != ("MLPBlock" if encoder else "FasterNetBlock"):
            continue
        a, norm, act, b = module.mlp
        if not (
            isinstance(norm, torch.nn.Identity)
            and isinstance(act, torch.nn.GELU)
            and act.approximate == "none"
            and a.bias is not None
            and b.bias is None
            and module.layer_scale is None
            and (not encoder or not module.training)
            and a.kernel_size == b.kernel_size == (1, 1)
            and a.weight.dtype == b.weight.dtype == torch.float16
        ):
            raise ValueError("unsupported MLP")
        module.forward = MethodType(forward, module)
        if use_spatial:
            module.spatial_mixing.forward = MethodType(spatial, module.spatial_mixing)
        changed += 1
    if changed not in ((3, 13) if encoder else (30,)):
        raise ValueError(f"unexpected block count: {changed}")
