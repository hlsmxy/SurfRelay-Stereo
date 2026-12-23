"""Fixed-grid, data-dependent neighbor propagation for CUDA Graphs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _direction(i):
    dy = tl.where((i == 2) | (i == 3), 0, tl.where((i == 1) | (i == 5) | (i == 7), -1, 1))
    dx = tl.where(i < 2, 0, tl.where((i == 3) | (i >= 6), -1, 1))
    return dy, dx


@triton.jit
def _compact(
    pred,
    gray,
    ids,
    count,
    h: tl.constexpr,
    w: tl.constexpr,
    block: tl.constexpr,
    gate: tl.constexpr,
):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    center = tl.load(pred + pos, pos < h * w, 0.0)
    active = tl.full((block,), 0, tl.int32)
    for k in tl.static_range(16 if gate == 0 else 8):
        dy, dx = _direction(k % 8)
        sy = pos // w + dy * (4 + 8 * (k // 8))
        sx = pos % w + dx * (4 + 8 * (k // 8))
        valid = (pos < h * w) & (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
        value = tl.load(pred + sy * w + sx, valid, 0.0)
        active |= (valid & (tl.abs(value - center) >= 2)).to(tl.int32)
    if gate:
        x = pos % w
        start_col = pos - x
        coord = x - center
        ix = tl.floor(coord).to(tl.int32)
        alpha = coord - ix
        left = tl.load(gray + pos, pos < h * w, 0.0)
        addr = gray + h * w + start_col
        a = tl.load(addr + tl.minimum(w - 1, tl.maximum(ix, 0)), pos < h * w, 0.0)
        z = tl.load(addr + tl.minimum(w - 1, tl.maximum(ix + 1, 0)), pos < h * w, 0.0)
        error = tl.abs(left - (a + alpha * (z - a)))
        sharp = tl.full((block,), 0, tl.int32)
        for k in tl.static_range(4):
            dy, dx = _direction(k)
            sy = pos // w + dy
            sx = x + dx
            valid = (pos < h * w) & (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
            value = tl.load(pred + sy * w + sx, valid, 0.0)
            sharp |= (valid & (tl.abs(value - center) >= gate / 12)).to(tl.int32)
        active &= sharp | ((coord >= 0) & (error > gate)).to(tl.int32)
    start = tl.atomic_add(count, tl.sum(active, 0))
    rank = tl.cumsum(active, 0) - 1
    tl.store(ids + start + rank, pos, active != 0)


@triton.jit
def _gray(rgb, gray, n: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    r = tl.load(rgb + i * 3, i < n, 0).to(tl.float32)
    g = tl.load(rgb + i * 3 + 1, i < n, 0).to(tl.float32)
    b = tl.load(rgb + i * 3 + 2, i < n, 0).to(tl.float32)
    tl.store(gray + i, (r + g + b) / 3, i < n)


@triton.jit
def _rgb(rgb, idx):
    r = tl.load(rgb + 3 * idx).to(tl.float32)
    g = tl.load(rgb + 3 * idx + 1).to(tl.float32)
    b = tl.load(rgb + 3 * idx + 2).to(tl.float32)
    return r, g, b


@triton.jit
def _clip(x):
    return tl.maximum(-4.0, tl.minimum(4.0, x)).to(tl.float16)


@triton.jit
def _project(pred, front, h: tl.constexpr, w: tl.constexpr):
    pos = tl.program_id(0) * 256 + tl.arange(0, 256)
    d = tl.load(pred + pos, pos < h * w, 0.0)
    match = pos % w - d
    col = tl.floor(match + 0.5).to(tl.int32)
    tl.atomic_max(
        front + pos // w * w + col, d, (pos < h * w) & (match >= 0) & (d > 0), sem="relaxed"
    )


@triton.jit
def _extract(
    pred,
    front,
    belief,
    rgb,
    gray,
    ids,
    count,
    cues,
    proposals,
    h: tl.constexpr,
    w: tl.constexpr,
    b: tl.constexpr,
    widths: tl.constexpr,
    channels: tl.constexpr,
):
    n = tl.load(count)
    for start in tl.range(tl.program_id(0) * b, n, tl.num_programs(0) * b, num_stages=1):
        _extract_tile(
            pred,
            front,
            belief,
            rgb,
            gray,
            ids,
            n,
            cues,
            proposals,
            h,
            w,
            b,
            start,
            widths,
            channels,
        )


@triton.jit
def _extract_tile(
    pred,
    front,
    belief,
    rgb,
    gray,
    ids,
    n,
    cues,
    proposals,
    h: tl.constexpr,
    w: tl.constexpr,
    b: tl.constexpr,
    start,
    widths: tl.constexpr,
    channels: tl.constexpr,
):
    row = start + tl.arange(0, b)
    pos = tl.load(ids + row, row < n, 0)
    y, x = pos // w, pos % w
    j = tl.arange(0, 32)
    dy, dx = _direction((j - 1) % 8)
    step = tl.where(j == 0, 0, tl.where(j <= 8, 4, 12))
    if widths == 25:
        step = tl.where(j > 16, 32, step)
    sy = y[:, None] + (dy * step)[None, :]
    sx = x[:, None] + (dx * step)[None, :]
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w) & (j[None, :] < widths)
    sy = tl.maximum(0, tl.minimum(h - 1, sy))
    sx = tl.maximum(0, tl.minimum(w - 1, sx))
    source = sy * w + sx
    d = tl.load(pred + source)
    delta = d - tl.load(pred + pos)[:, None]
    match = x[:, None] - d
    ix = tl.floor(match).to(tl.int32)
    frac = match - ix
    dest = row[:, None] * widths + j[None, :]
    mask = (row[:, None] < n) & (j[None, :] < widths)
    tl.store(proposals + dest, tl.where(valid & (tl.abs(delta) >= 2), d, -1.0), mask)
    near = tl.sum((valid & (tl.abs(delta) < 2)).to(tl.float32), 1) / widths
    # Adjacent lanes write the same channel for neighboring proposals.
    base = cues + row[:, None] * (channels * widths) + j[None, :]
    if belief is not None:
        ph: tl.constexpr = ((h + 31) // 32 * 32 - h) // 2
        pw: tl.constexpr = ((w + 31) // 32 * 32 - w) // 2
        cols: tl.constexpr = (w + 31) // 32 * 8
        plane: tl.constexpr = (h + 31) // 32 * 8 * cols
        center = ((y + ph) // 4 * cols + (x + pw) // 4)[:, None]
        donor = (sy + ph) // 4 * cols + (sx + pw) // 4
        for k in tl.static_range(4):
            index = tl.floor(d / 4).to(tl.int32) + k - 1
            ok = (index >= 0) & (index < 48)
            p = tl.load(belief + index * plane + center, ok, 0.0)
            q = tl.load(belief + index * plane + donor, ok, 0.0)
            tl.store(base + (24 + k) * widths, 2 * tl.sqrt(p), mask)
            tl.store(base + (28 + k) * widths, 2 * tl.sqrt(q), mask)
    elif channels == 32 and front is None:
        before = tl.load(gray + pos)[:, None]
        largest = tl.full((b, 32), 0.0, tl.float32)
        for k in tl.static_range(4):
            ray_y = ((3 - k) * y[:, None] + (k + 1) * sy) // 4
            ray_x = ((3 - k) * x[:, None] + (k + 1) * sx) // 4
            value = tl.load(gray + ray_y * w + ray_x)
            edge = tl.abs(value - before) / 32
            largest = tl.maximum(largest, edge)
            tl.store(base + (24 + k) * widths, _clip(edge), mask)
            if k < 3:
                gap = tl.abs(tl.load(pred + ray_y * w + ray_x) - d) / 8
                tl.store(base + (28 + k) * widths, _clip(gap), mask)
            before = value
        tl.store(base + 31 * widths, _clip(largest), mask)
    elif channels == 32:
        col = tl.floor(match + 0.5).to(tl.int32)
        for k in tl.static_range(5):
            shift = (0, -1, 1, -3, 3)[k]
            near_d = tl.load(front + y[:, None] * w + tl.maximum(0, tl.minimum(w - 1, col + shift)))
            if k == 0:
                tl.store(base + 24 * widths, _clip((near_d - d) / 12), mask)
                tl.store(base + 25 * widths, (near_d > 0).to(tl.float16), mask)
                tl.store(base + 26 * widths, (near_d > d + 2).to(tl.float16), mask)
                tl.store(base + 27 * widths, _clip(match - col), mask)
            else:
                tl.store(base + (27 + k) * widths, _clip((near_d - d) / 12), mask)
    tl.store(base, _clip(d / 48), mask)
    tl.store(base + widths, _clip(delta / 12), mask)
    tl.store(base + 2 * widths, _clip(tl.abs(delta) / 12), mask)
    tl.store(base + 3 * widths, (sy - y[:, None]) / 12, mask)
    tl.store(base + 4 * widths, (sx - x[:, None]) / 12, mask)
    tl.store(base + 5 * widths, valid.to(tl.float32), mask)
    tl.store(base + 6 * widths, (match >= 0).to(tl.float32), mask)
    tl.store(base + 7 * widths, near[:, None], mask)
    lr, lg, lb = _rgb(rgb, pos)
    pr, pg, pb = _rgb(rgb, source)
    rr, rg, rb = _rgb(rgb, (h + y[:, None]) * w + tl.maximum(0, tl.minimum(w - 1, ix)))
    tr, tg, tb = _rgb(rgb, (h + y[:, None]) * w + tl.maximum(0, tl.minimum(w - 1, ix + 1)))
    cr, cg, cb = rr + frac * (tr - rr), rg + frac * (tg - rg), rb + frac * (tb - rb)
    center = (cr + cg + cb) / 3
    pr, pg, pb = pr - lr[:, None], pg - lg[:, None], pb - lb[:, None]
    cr, cg, cb = cr - lr[:, None], cg - lg[:, None], cb - lb[:, None]
    tl.store(base + 8 * widths, _clip((tl.abs(pr) + tl.abs(pg) + tl.abs(pb)) / 96), mask)
    tl.store(base + 9 * widths, _clip((tl.abs(cr) + tl.abs(cg) + tl.abs(cb)) / 96), mask)
    tl.store(base + 10 * widths, _clip(pr / 32), mask)
    tl.store(base + 11 * widths, _clip(pg / 32), mask)
    tl.store(base + 12 * widths, _clip(pb / 32), mask)
    tl.store(base + 13 * widths, _clip(cr / 32), mask)
    tl.store(base + 14 * widths, _clip(cg / 32), mask)
    tl.store(base + 15 * widths, _clip(cb / 32), mask)
    origin = tl.load(gray + pos)
    for level in tl.static_range(2):
        aa = tl.full((b,), 0.0, tl.float32)
        bb = tl.full((b, 32), 0.0, tl.float32)
        ab = tl.full((b, 32), 0.0, tl.float32)
        err = tl.full((b, 32), 0.0, tl.float32)
        support = tl.full((b, 32), 0.0, tl.float32)
        affinity = tl.full((b, 32), 0.0, tl.float32)
        for k in range(8):
            uy, ux = _direction(k)
            py = tl.maximum(0, tl.minimum(h - 1, y + uy * (1 + 2 * level)))
            px = tl.maximum(0, tl.minimum(w - 1, x + ux * (1 + 2 * level)))
            off = py * w + px
            a = tl.load(gray + off) - origin
            rx = ix + ux * (1 + 2 * level)
            sa = tl.load(gray + (h + py[:, None]) * w + tl.maximum(0, tl.minimum(w - 1, rx)))
            sb = tl.load(gray + (h + py[:, None]) * w + tl.maximum(0, tl.minimum(w - 1, rx + 1)))
            right = sa + frac * (sb - sa) - center
            close = (tl.abs(tl.load(pred + off)[:, None] - d) < 2).to(tl.float32)
            aa += a * a
            bb += right * right
            ab += a[:, None] * right
            err += tl.abs(a[:, None] - right)
            support += close
            affinity += tl.exp(-tl.abs(a) / 12)[:, None] * close
        ptr = base + (16 + 4 * level) * widths
        tl.store(ptr, ab * tl.rsqrt((aa[:, None] + 128) * (bb + 128)), mask)
        tl.store(ptr + widths, _clip(err / 256), mask)
        tl.store(ptr + 2 * widths, support / 8, mask)
        tl.store(ptr + 3 * widths, affinity / 8, mask)


def extract(rgb, pred, gate=0, wide=False, visibility=False, belief=None, path=False):
    if path and (visibility or belief is not None):
        raise ValueError("path needs eight free channels")
    h, w = pred.shape
    widths = 25 if wide else 17
    if not (rgb.shape == (2, h, w, 3) and rgb.is_contiguous() and pred.is_contiguous()):
        raise ValueError("invalid input layout")
    ids = torch.empty(h * w, device=pred.device, dtype=torch.int32)
    count = torch.zeros(1, device=pred.device, dtype=torch.int32)
    gray = torch.empty(2 * h * w, device=pred.device, dtype=torch.float32)
    _gray[(triton.cdiv(2 * h * w, 256),)](rgb, gray, 2 * h * w)
    _compact[(triton.cdiv(h * w, 256),)](pred, gray, ids, count, h, w, 256, gate)
    if belief is not None:
        if visibility or belief.shape != (1, 48, (h + 31) // 32 * 8, (w + 31) // 32 * 8):
            raise ValueError("invalid belief grid")
        belief = belief.contiguous()
    channels = 32 if visibility or belief is not None or path else 24
    front = None
    if visibility:
        front = torch.zeros_like(pred, dtype=torch.float32)
        _project[(triton.cdiv(h * w, 256),)](pred, front, h, w)
    cues = torch.empty(
        (h * w, channels, widths), device=pred.device, dtype=torch.float16
    ).transpose(1, 2)
    proposals = torch.empty((h * w, widths), device=pred.device, dtype=torch.float32)
    _extract[(min(2048, triton.cdiv(h * w, 8)),)](
        pred,
        front,
        belief,
        rgb,
        gray,
        ids,
        count,
        cues,
        proposals,
        h,
        w,
        8,
        widths,
        channels,
        num_warps=4,
    )
    return ids, count, cues, proposals


@triton.jit
def _silu(x):
    t = x.to(tl.float16).to(tl.float32)
    return (t * tl.sigmoid(t)).to(tl.float16)


@triton.jit
def _rank(
    ids,
    count,
    cues,
    proposals,
    out,
    w0,
    b0,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    threshold: tl.constexpr,
    b: tl.constexpr,
    widths: tl.constexpr,
    channels: tl.constexpr,
):
    n = tl.load(count)
    for start in tl.range(tl.program_id(0) * b, n, tl.num_programs(0) * b, num_stages=1):
        _rank_tile(
            ids,
            n,
            cues,
            proposals,
            out,
            w0,
            b0,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            threshold,
            b,
            start,
            widths,
            channels,
        )


@triton.jit
def _rank_tile(
    ids,
    n,
    cues,
    proposals,
    out,
    w0,
    b0,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    threshold: tl.constexpr,
    b: tl.constexpr,
    start,
    widths: tl.constexpr,
    channels: tl.constexpr,
):
    row = start + tl.arange(0, b)
    i = tl.arange(0, b * 32)
    r = start + i // 32
    offset = r * widths + i % 32
    ok = (r < n) & (i % 32 < widths)
    k = tl.arange(0, 32)
    j = tl.arange(0, 16)
    addr = (r * (channels * widths) + i % 32)[:, None] + k[None, :] * widths
    x = tl.load(cues + addr, ok[:, None] & (k[None, :] < channels), 0.0)
    a = tl.load(w0 + k[None, :] * channels + k[:, None], k[:, None] < channels, 0.0)
    hidden = _silu(tl.dot(x, a) + tl.load(b0 + k)[None, :])
    a1 = tl.load(w1 + j[None, :] * 32 + k[:, None])
    local = _silu(tl.dot(hidden, a1) + tl.load(b1 + j)[None, :])
    tile = tl.reshape(tl.where(ok[:, None], local, 0.0).to(tl.float32), (b, 32, 16))
    anchor = tl.sum(tl.where(k[None, :, None] == 0, tile, 0.0), axis=1)
    context = tl.sum(tile, axis=1) / widths
    # The second projection's anchor and pooled terms are shared by all proposals.
    wa = tl.load(w2 + k[None, :] * 48 + j[:, None])
    wb = tl.load(w2 + k[None, :] * 48 + 16 + j[:, None])
    wc = tl.load(w2 + k[None, :] * 48 + 32 + j[:, None])
    combined = tl.dot(local, wa)
    anchor_rows = tl.reshape(tl.broadcast_to(anchor[:, None, :], (b, 32, 16)), (b * 32, 16))
    context_rows = tl.reshape(tl.broadcast_to(context[:, None, :], (b, 32, 16)), (b * 32, 16))
    combined = tl.dot(anchor_rows.to(tl.float16), wb, combined)
    combined = tl.dot(context_rows.to(tl.float16), wc, combined)
    hidden2 = _silu(combined + tl.load(b2 + k)[None, :])
    wd = tl.load(w3 + j[None, :] * 32 + k[:, None], j[None, :] < 3, 0.0)
    z = (tl.dot(hidden2, wd) + tl.load(b3 + j, j < 3, 0.0)[None, :]).to(tl.float16).to(tl.float32)
    z0 = tl.sum(tl.where(j[None, :] == 0, z, 0.0), axis=1)
    z1 = tl.sum(tl.where(j[None, :] == 1, z, 0.0), axis=1)
    z2 = tl.sum(tl.where(j[None, :] == 2, z, 0.0), axis=1)
    peak = tl.maximum(z0, tl.maximum(z1, z2))
    damage, neutral, repair = tl.exp(z0 - peak), tl.exp(z1 - peak), tl.exp(z2 - peak)
    value = (repair - damage) / (damage + neutral + repair)
    candidate = tl.load(proposals + offset, ok, -1.0)
    scores = tl.reshape(tl.where(candidate > 0, value, -1.0), (b, 32))
    best, index = tl.max(scores, axis=1, return_indices=True)
    keep = (row < n) & (best > threshold)
    choice = tl.load(proposals + row * widths + index, keep, 0.0)
    pos = tl.load(ids + row, keep, 0)
    tl.store(out + pos, choice, keep)


def propagate(model, rgb, pred, threshold, gate=0, belief=None):
    if getattr(model, "belief", False) != (belief is not None):
        raise ValueError("posterior and selector disagree")
    if not 0 <= threshold <= 1:
        raise ValueError("invalid propagation threshold")
    ids, count, cues, proposals = extract(
        rgb,
        pred,
        gate,
        getattr(model, "wide", False),
        getattr(model, "visibility", False),
        belief,
        getattr(model, "path", False),
    )
    out = pred.clone()
    _rank[(min(2048, triton.cdiv(pred.numel(), 4)),)](
        ids,
        count,
        cues,
        proposals,
        out,
        *model.parameters(),
        threshold,
        4,
        proposals.shape[1],
        cues.shape[2],
        num_warps=4,
    )
    return out
